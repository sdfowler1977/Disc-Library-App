//! APNG animation import and export, end to end over the shipped binary, the
//! settings registry and the served MCP surface.
//!
//! Every leg here runs the shipped binary over real material written into an
//! isolated temporary folder - no mocks, and no program outside the package is
//! started. The material is a real APNG assembled by a writer this test
//! carries of its own, a directory of still PNG pictures, a real H.264 MP4
//! produced by the shipped photo slideshow operation, and a real timeline edit
//! list built from the shipped timeline library. The APNG each export writes
//! is read back off the disk by a structural parser this test carries of its
//! own, which walks every chunk, checks every CRC, and reads the geometry,
//! the frame count, the loop count and the delays; when the export stores its
//! frames, the parser also lifts the raw pixels out of the stored DEFLATE
//! blocks and checks they are the pictures the export was built from. The
//! product is then asked to import the same animation and must agree.

use disc_library::timeline_edl::{Clip, Rational, Timebase, Timeline, TrackKind};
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

/// The width of the fixture movie pictures.
const WIDTH: usize = 320;

/// The height of the fixture movie pictures.
const HEIGHT: usize = 180;

/// The four colours the fixture movie pictures are painted in, so a decoded
/// frame can be tied back to the picture the export was built from.
const SLIDES: [[u8; 3]; 4] = [[220, 40, 40], [40, 200, 60], [50, 80, 220], [235, 235, 235]];

/// The width of every fixture APNG picture.
const FIX_WIDTH: usize = 8;

/// The height of every fixture APNG picture.
const FIX_HEIGHT: usize = 8;

/// The PNG signature every PNG and APNG stream opens with.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];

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

/// Runs one APNG animation request over the command line and answers with the
/// refusal the product gave.
fn refused(dir: &Path, request: Value) -> String {
    let output = process(dir)
        .args(["--apng-animation", &request.to_string()])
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
    cli(dir, &["--apng-animation", &request.to_string()])
}

// ---------------------------------------------------------------------------
// The APNG and PNG writers this test carries of its own
// ---------------------------------------------------------------------------

/// The CRC-32 of the PNG format, over the chunk type and its payload.
fn crc32(data: &[u8]) -> u32 {
    let mut c = !0u32;
    for &byte in data {
        c ^= byte as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                (c >> 1) ^ 0xedb8_8320
            } else {
                c >> 1
            };
        }
    }
    !c
}

/// The Adler-32 of the zlib format over the raw bytes of a stream.
fn adler32(data: &[u8]) -> u32 {
    let mut a = 1u32;
    let mut b = 0u32;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

/// Wraps raw bytes in a zlib stream of stored DEFLATE blocks, the cheapest
/// encoding the format carries and the one this test can read back.
fn stored_zlib(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    if raw.is_empty() {
        out.extend([1, 0, 0, 0xff, 0xff]);
    } else {
        let chunks: Vec<&[u8]> = raw.chunks(65535).collect();
        for (index, chunk) in chunks.iter().enumerate() {
            out.push(if index + 1 == chunks.len() { 1 } else { 0 });
            out.extend((chunk.len() as u16).to_le_bytes());
            out.extend((!(chunk.len() as u16)).to_le_bytes());
            out.extend_from_slice(chunk);
        }
    }
    out.extend(adler32(raw).to_be_bytes());
    out
}

/// One PNG chunk: its length, its type, its payload and its checksum.
fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + data.len());
    out.extend((data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc_input = Vec::with_capacity(4 + data.len());
    crc_input.extend_from_slice(kind);
    crc_input.extend_from_slice(data);
    out.extend(crc32(&crc_input).to_be_bytes());
    out
}

/// The image header of an eight-bit RGBA picture.
fn ihdr(width: u32, height: u32) -> [u8; 13] {
    let mut out = [0u8; 13];
    out[0..4].copy_from_slice(&width.to_be_bytes());
    out[4..8].copy_from_slice(&height.to_be_bytes());
    out[8] = 8;
    out[9] = 6;
    out
}

/// One colour repeated over a whole picture.
fn solid(width: usize, height: usize, rgba: [u8; 4]) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height * 4);
    for _ in 0..width * height {
        out.extend_from_slice(&rgba);
    }
    out
}

/// The raw image data of a picture: an unfiltered line per row.
fn raw_rgba(rgba: &[u8], width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rgba.len() + rgba.len() / (width * 4));
    for row in rgba.chunks(width * 4) {
        out.push(0);
        out.extend_from_slice(row);
    }
    out
}

/// Writes one solid still picture as a PNG and answers with nothing.
fn write_png(path: &Path, width: usize, height: usize, rgba: &[u8]) {
    let mut out = PNG_SIGNATURE.to_vec();
    out.extend(chunk(b"IHDR", &ihdr(width as u32, height as u32)));
    out.extend(chunk(b"IDAT", &stored_zlib(&raw_rgba(rgba, width))));
    out.extend(chunk(b"IEND", &[]));
    fs::write(path, out).unwrap();
}

/// Writes a folder of solid still pictures named as pictures and answers
/// with the folder.
fn write_png_folder(dir: &Path, name: &str, colours: &[[u8; 4]]) -> PathBuf {
    let folder = dir.join(name);
    fs::create_dir_all(&folder).unwrap();
    for (index, colour) in colours.iter().enumerate() {
        write_png(
            &folder.join(format!("frame-{:04}.png", index + 1)),
            FIX_WIDTH,
            FIX_HEIGHT,
            &solid(FIX_WIDTH, FIX_HEIGHT, *colour),
        );
    }
    folder
}

/// Assembles a whole-canvas APNG out of the given frames. Every frame is a
/// tuple of its delay, its disposal and blend operators and its colour.
fn build_apng(
    width: u32,
    height: u32,
    num_plays: u32,
    frames: &[(u16, u16, u8, u8, [u8; 4])],
) -> Vec<u8> {
    let mut out = PNG_SIGNATURE.to_vec();
    out.extend(chunk(b"IHDR", &ihdr(width, height)));
    let mut actl = Vec::new();
    actl.extend_from_slice(&(frames.len() as u32).to_be_bytes());
    actl.extend_from_slice(&num_plays.to_be_bytes());
    out.extend(chunk(b"acTL", &actl));
    for (seq, (delay_num, delay_den, dispose, blend, colour)) in frames.iter().enumerate() {
        let mut fctl = Vec::new();
        fctl.extend_from_slice(&(seq as u32).to_be_bytes());
        fctl.extend_from_slice(&width.to_be_bytes());
        fctl.extend_from_slice(&height.to_be_bytes());
        fctl.extend_from_slice(&0u32.to_be_bytes());
        fctl.extend_from_slice(&0u32.to_be_bytes());
        fctl.extend_from_slice(&delay_num.to_be_bytes());
        fctl.extend_from_slice(&delay_den.to_be_bytes());
        fctl.push(*dispose);
        fctl.push(*blend);
        out.extend(chunk(b"fcTL", &fctl));
        let rgba = solid(width as usize, height as usize, *colour);
        let zled = stored_zlib(&raw_rgba(&rgba, width as usize));
        if seq == 0 {
            out.extend(chunk(b"IDAT", &zled));
        } else {
            let mut fdat = Vec::with_capacity(4 + zled.len());
            fdat.extend_from_slice(&(seq as u32).to_be_bytes());
            fdat.extend_from_slice(&zled);
            out.extend(chunk(b"fdAT", &fdat));
        }
    }
    out.extend(chunk(b"IEND", &[]));
    out
}

/// Writes one solid fixture movie picture and answers with its path.
fn write_slide(dir: &Path, name: &str, colour: [u8; 3]) -> PathBuf {
    let path = dir.join(name);
    let mut bytes = format!("P6\n{WIDTH} {HEIGHT}\n255\n").into_bytes();
    for _ in 0..WIDTH * HEIGHT {
        bytes.extend_from_slice(&colour);
    }
    fs::write(&path, bytes).unwrap();
    path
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
// An APNG reader this test carries of its own
// ---------------------------------------------------------------------------

/// A whole APNG, parsed independently of the encoder that wrote it.
struct Apng {
    width: u32,
    height: u32,
    num_frames: u32,
    num_plays: u32,
    delays: Vec<(u32, u32)>,
    /// The raw pixels of every frame lifted out of its stored DEFLATE
    /// stream, or `None` for a frame the export compressed with Huffman
    /// codes.
    frames_raw: Vec<Option<Vec<u8>>>,
}

/// The readable name of a chunk type.
fn kind_name(kind: &[u8; 4]) -> String {
    String::from_utf8_lossy(kind).into_owned()
}

/// Lifts the raw pixels out of one stored zlib stream, or answers `None`
/// when the stream is compressed rather than stored. The trailer checksum is
/// checked against the bytes it covers.
fn stored_raw(zled: &[u8]) -> Option<Vec<u8>> {
    if zled.len() < 6 {
        return None;
    }
    let mut pos = 2usize;
    let mut out = Vec::new();
    loop {
        if pos + 5 > zled.len() {
            return None;
        }
        let header = zled[pos];
        if header & 6 != 0 {
            return None;
        }
        let last = header & 1 != 0;
        let len = u16::from_le_bytes([zled[pos + 1], zled[pos + 2]]) as usize;
        let nlen = u16::from_le_bytes([zled[pos + 3], zled[pos + 4]]);
        if nlen != !(len as u16) {
            return None;
        }
        pos += 5;
        if pos + len > zled.len() {
            return None;
        }
        out.extend_from_slice(&zled[pos..pos + len]);
        pos += len;
        if last {
            break;
        }
    }
    if pos + 4 > zled.len() {
        return None;
    }
    let trailer = u32::from_be_bytes([zled[pos], zled[pos + 1], zled[pos + 2], zled[pos + 3]]);
    assert_eq!(trailer, adler32(&out), "the stored stream closes with its checksum");
    Some(out)
}

/// Reads an APNG: walks every chunk, checks every CRC, reads the geometry,
/// the frame count, the loop count and the delays, and lifts the pixels of
/// every frame the export stored.
fn read_apng(bytes: &[u8]) -> Apng {
    assert!(
        bytes.len() > 8 && bytes[..8] == PNG_SIGNATURE,
        "an APNG export opens with the PNG signature"
    );
    let mut pos = 8usize;
    let (mut width, mut height) = (0u32, 0u32);
    let (mut num_frames, mut num_plays) = (0u32, 0u32);
    let mut saw_ihdr = false;
    let mut saw_actl = false;
    let mut saw_iend = false;
    let mut delays: Vec<(u32, u32)> = Vec::new();
    let mut frames_raw: Vec<Option<Vec<u8>>> = Vec::new();
    let mut fctl_seqs: Vec<u32> = Vec::new();
    let mut fdat_seqs: Vec<u32> = Vec::new();
    while pos + 8 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
        let end = pos + 12 + len;
        assert!(
            end <= bytes.len(),
            "the {} chunk stays inside the file",
            kind_name(&kind)
        );
        let data = &bytes[pos + 8..pos + 8 + len];
        let mut crc_input = Vec::with_capacity(4 + len);
        crc_input.extend_from_slice(&kind);
        crc_input.extend_from_slice(data);
        let stored_crc = u32::from_be_bytes([
            bytes[pos + 8 + len],
            bytes[pos + 9 + len],
            bytes[pos + 10 + len],
            bytes[pos + 11 + len],
        ]);
        assert_eq!(
            stored_crc,
            crc32(&crc_input),
            "the {} chunk carries its checksum",
            kind_name(&kind)
        );
        match &kind {
            b"IHDR" => {
                assert!(!saw_ihdr, "the file carries one IHDR");
                assert!(data.len() >= 13, "the IHDR carries thirteen bytes");
                width = u32::from_be_bytes(data[0..4].try_into().unwrap());
                height = u32::from_be_bytes(data[4..8].try_into().unwrap());
                assert_eq!(data[8], 8, "the frames carry eight-bit samples");
                assert_eq!(data[9], 6, "the frames carry alpha");
                saw_ihdr = true;
            }
            b"acTL" => {
                assert!(saw_ihdr && !saw_actl, "the animation chunk follows the IHDR once");
                assert!(data.len() >= 8, "the animation chunk carries eight bytes");
                num_frames = u32::from_be_bytes(data[0..4].try_into().unwrap());
                num_plays = u32::from_be_bytes(data[4..8].try_into().unwrap());
                saw_actl = true;
            }
            b"fcTL" => {
                assert!(saw_ihdr && saw_actl, "a frame control follows the animation chunk");
                assert_eq!(data.len(), 26, "a frame control carries twenty-six bytes");
                fctl_seqs.push(u32::from_be_bytes(data[0..4].try_into().unwrap()));
                let delay_num = u16::from_be_bytes(data[20..22].try_into().unwrap()) as u32;
                let delay_den = u16::from_be_bytes(data[22..24].try_into().unwrap()) as u32;
                assert!(delay_den > 0, "a frame delay divides by a positive denominator");
                delays.push((delay_num, delay_den));
                assert!(
                    data[24] <= 2,
                    "the disposal {} is one of the format's three",
                    data[24]
                );
                assert!(
                    data[25] <= 1,
                    "the blend {} is one of the format's two",
                    data[25]
                );
            }
            b"IDAT" => {
                assert!(saw_ihdr, "the first picture follows the IHDR");
                assert!(fdat_seqs.is_empty(), "the first picture travels as an IDAT");
                frames_raw.push(stored_raw(data));
            }
            b"fdAT" => {
                assert!(saw_ihdr && saw_actl, "a further picture follows the animation chunk");
                assert!(data.len() > 4, "a further picture carries its sequence number");
                fdat_seqs.push(u32::from_be_bytes(data[0..4].try_into().unwrap()));
                frames_raw.push(stored_raw(&data[4..]));
            }
            b"IEND" => {
                assert_eq!(end, bytes.len(), "the IEND closes the file");
                saw_iend = true;
            }
            other => panic!("the unexpected chunk {}", kind_name(other)),
        }
        pos = end;
        if saw_iend {
            break;
        }
    }
    assert!(
        saw_ihdr && saw_actl && saw_iend,
        "the file carries an IHDR, an acTL and an IEND"
    );
    assert_eq!(
        delays.len(),
        num_frames as usize,
        "every frame carries a frame control chunk"
    );
    assert_eq!(
        frames_raw.len(),
        num_frames as usize,
        "every frame carries its pixels"
    );
    assert_eq!(
        fctl_seqs,
        (0..num_frames).collect::<Vec<_>>(),
        "the frame controls are numbered in order"
    );
    assert_eq!(
        fdat_seqs,
        (1..num_frames).collect::<Vec<_>>(),
        "the further pictures follow their frame controls"
    );
    Apng {
        width,
        height,
        num_frames,
        num_plays,
        delays,
        frames_raw,
    }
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
fn the_import_writes_an_edit_list_and_a_frame_folder() {
    let dir = scratch("apng-import");
    let source = dir.join("clip.apng");
    fs::write(
        &source,
        build_apng(
            FIX_WIDTH as u32,
            FIX_HEIGHT as u32,
            3,
            &[
                (100, 1000, 1, 0, [255, 0, 0, 255]),
                (100, 1000, 1, 0, [0, 255, 0, 255]),
                (100, 1000, 0, 0, [0, 0, 255, 255]),
            ],
        ),
    )
    .unwrap();
    let output = dir.join("clip.edl");
    let frames_dir = dir.join("frames");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "import",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frames_dir": frames_dir.to_string_lossy(),
        }),
    );
    assert_eq!(receipt["operation"], "apng_animation");
    assert_eq!(receipt["action"], "import");
    assert_eq!(receipt["timeline"], "clip");
    assert_eq!(receipt["frames"], 3);
    assert_eq!(receipt["frames_in_source"], 3);
    assert_eq!(receipt["width"], FIX_WIDTH);
    assert_eq!(receipt["height"], FIX_HEIGHT);
    assert_eq!(receipt["frame_rate"], "10/1");
    assert_eq!(receipt["num_plays"], 3);
    assert_eq!(receipt["loops"], 3);
    assert_eq!(
        receipt["delays"],
        json!(["100/1000", "100/1000", "100/1000"])
    );
    assert_eq!(receipt["disposal_counts"]["background"], 2);
    assert_eq!(receipt["disposal_counts"]["none"], 1);
    assert_eq!(receipt["blend_counts"]["source"], 3);
    assert_eq!(receipt["frames_written"], 3);
    assert!(output.is_file());
    // The frame folder carries one PNG per frame, at the canvas geometry.
    for index in 1..=3 {
        let bytes = fs::read(frames_dir.join(format!("frame-{index:04}.png"))).unwrap();
        assert_eq!(&bytes[..8], &PNG_SIGNATURE);
        assert_eq!(
            u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]),
            FIX_WIDTH as u32
        );
        assert_eq!(
            u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]),
            FIX_HEIGHT as u32
        );
    }
    // The edit list reads back as the timeline it stands for.
    let text = fs::read_to_string(&output).unwrap();
    let timeline =
        Timeline::from_edl_text(&text, Rational::new(10, 1)).expect("the edit list reads");
    assert_eq!(timeline.tracks[0].clips.len(), 3);
    assert_eq!(timeline.frame_rate, Rational::new(10, 1));
    // A second import refuses to write over the first.
    let refusal = refused(
        dir.path(),
        json!({
            "action": "import",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("already there"),
        "the refusal names the existing output: {refusal}"
    );
    // With the overwrite asked for, it runs over a frame range instead.
    let receipt = operation(
        dir.path(),
        json!({
            "action": "import",
            "source": source.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frames_dir": frames_dir.to_string_lossy(),
            "overwrite": true,
            "frame_start": 1,
            "frame_end": 2,
        }),
    );
    assert_eq!(receipt["frames"], 2);
    assert_eq!(receipt["frames_written"], 2);
}

#[test]
fn the_export_writes_an_apng_that_reads_back() {
    let dir = scratch("apng-export");
    let colours = [
        [220, 40, 40, 255u8],
        [40, 200, 60, 255],
        [50, 80, 220, 255],
    ];
    let folder = write_png_folder(dir.path(), "frames", &colours);
    let output = dir.join("out.apng");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": "10",
            "num_plays": 2,
            "compression": "stored",
        }),
    );
    assert_eq!(receipt["operation"], "apng_animation");
    assert_eq!(receipt["action"], "export");
    assert_eq!(receipt["frames"], 3);
    assert_eq!(receipt["width"], FIX_WIDTH);
    assert_eq!(receipt["height"], FIX_HEIGHT);
    assert_eq!(receipt["fps"], "10/1");
    assert_eq!(receipt["source_fps"], "25/1");
    assert_eq!(receipt["num_plays"], 2);
    assert_eq!(receipt["compression"], "stored");
    assert_eq!(receipt["alpha"], "keep");
    assert_eq!(receipt["blend"], "over");
    assert_eq!(receipt["disposal"], "background");
    assert_eq!(receipt["frame_start"], 0);
    assert_eq!(receipt["frame_end"], 2);
    assert!(output.is_file());
    // The written animation carries the timing and the pictures it was
    // built from, chunk by chunk and checksum by checksum.
    let apng = read_apng(&fs::read(&output).unwrap());
    assert_eq!(apng.width, FIX_WIDTH as u32);
    assert_eq!(apng.height, FIX_HEIGHT as u32);
    assert_eq!(apng.num_frames, 3);
    assert_eq!(apng.num_plays, 2);
    assert_eq!(apng.delays, vec![(100, 1000); 3]);
    for (index, colour) in colours.iter().enumerate() {
        let raw = apng.frames_raw[index]
            .as_ref()
            .expect("the stored frame lifts out of its stream");
        assert_eq!(
            &raw[1..5],
            &colour[..],
            "frame {index} carries the picture the export read"
        );
    }
    // The product imports the animation it just wrote and agrees.
    let back = operation(
        dir.path(),
        json!({
            "action": "import",
            "source": output.to_string_lossy(),
            "output": dir.join("back.edl").to_string_lossy(),
        }),
    );
    assert_eq!(back["frames"], 3);
    assert_eq!(back["frame_rate"], "10/1");
    assert_eq!(back["num_plays"], 2);
    // A second export refuses to write over the first; the overwrite runs.
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("already there"),
        "the refusal names the existing output: {refusal}"
    );
    let rerun = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "overwrite": true,
            "compression": "stored",
        }),
    );
    assert_eq!(rerun["frames"], 3, "the overwrite runs");
}

#[test]
fn the_timeline_export_reads_the_reels_and_the_holes() {
    let dir = scratch("apng-timeline");
    // A timeline of two clips on one reel with a hole between them.
    let mut timeline = Timeline::new("test", Rational::new(10, 1));
    let track = timeline.add_track(
        TrackKind::Video,
        "V1",
        Timebase::new(Rational::new(10, 1)),
    );
    timeline.tracks[track].clips.push(Clip::new(
        "one",
        "AX",
        Rational::from_int(0),
        Rational::new(3, 10),
        Rational::from_int(0),
    ));
    timeline.tracks[track].clips.push(Clip::new(
        "two",
        "AX",
        Rational::from_int(0),
        Rational::new(3, 10),
        Rational::new(5, 10),
    ));
    let text = timeline.to_edl_text().unwrap();
    // The reel: three still pictures.
    let colours = [
        [11, 12, 13, 255u8],
        [21, 22, 23, 255],
        [31, 32, 33, 255],
    ];
    let folder = write_png_folder(dir.path(), "reel", &colours);
    let output = dir.join("out.apng");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "timeline_text": text,
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": "10",
            "num_plays": 1,
            "compression": "stored",
        }),
    );
    assert_eq!(receipt["timeline"], "test");
    assert_eq!(receipt["frames"], 8);
    assert_eq!(receipt["num_plays"], 1);
    assert!(output.is_file());
    let apng = read_apng(&fs::read(&output).unwrap());
    assert_eq!(apng.num_frames, 8);
    assert_eq!(apng.delays, vec![(100, 1000); 8]);
    // The clips read the reel; the holes stay transparent.
    let expected = [
        Some(&colours[0]),
        Some(&colours[1]),
        Some(&colours[2]),
        None,
        None,
        Some(&colours[0]),
        Some(&colours[1]),
        Some(&colours[2]),
    ];
    for (index, want) in expected.iter().enumerate() {
        let raw = apng.frames_raw[index]
            .as_ref()
            .expect("the stored frame lifts out of its stream");
        let pixel = [raw[1], raw[2], raw[3], raw[4]];
        match want {
            Some(colour) => assert_eq!(
                pixel, **colour,
                "timeline frame {index} carries the reel picture"
            ),
            None => assert_eq!(
                pixel,
                [0, 0, 0, 0],
                "timeline frame {index} is the hole the edit list reads"
            ),
        }
    }
}

#[test]
fn the_export_reads_real_video() {
    let dir = scratch("apng-video");
    let video = write_video(dir.path(), "reel");
    let output = dir.join("out.apng");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": video.to_string_lossy(),
            "output": output.to_string_lossy(),
            "compression": "stored",
        }),
    );
    let frames = receipt["frames"].as_u64().expect("the receipt counts frames");
    assert!(
        frames >= 4,
        "the fixture movie carries several pictures: {receipt}"
    );
    assert_eq!(receipt["source_fps"], "25/1");
    assert_eq!(receipt["fps"], "25/1");
    assert_eq!(receipt["width"], WIDTH);
    assert_eq!(receipt["height"], HEIGHT);
    let apng = read_apng(&fs::read(&output).unwrap());
    assert_eq!(apng.num_frames as u64, frames);
    assert_eq!(apng.width, WIDTH as u32);
    assert_eq!(apng.height, HEIGHT as u32);
    assert!(
        apng.delays.iter().all(|&(num, den)| (num, den) == (40, 1000)),
        "the export plays the video at its own rate: {:?}",
        apng.delays
    );
    // The first frame carries the first slide of the movie.
    let raw = apng.frames_raw[0]
        .as_ref()
        .expect("the stored frame lifts out of its stream");
    let first = [raw[1], raw[2], raw[3]];
    let drift = first
        .iter()
        .zip(SLIDES[0])
        .map(|(actual, wanted)| actual.abs_diff(wanted))
        .max()
        .unwrap();
    assert!(
        drift <= 24,
        "the first frame carries the first slide: {first:?} against {:?} drifts {drift}",
        SLIDES[0]
    );
}

#[test]
fn the_refusals_name_the_problem_and_write_nothing() {
    let dir = scratch("apng-refusals");
    // A request with no action says so.
    let refusal = refused(
        dir.path(),
        json!({"output": dir.join("x.apng").to_string_lossy()}),
    );
    assert!(
        refusal.contains("no action"),
        "the refusal names the missing action: {refusal}"
    );
    // An action the operation does not carry is named against its set.
    let refusal = refused(
        dir.path(),
        json!({"action": "render", "output": dir.join("x.apng").to_string_lossy()}),
    );
    assert!(
        refusal.contains("is not one of"),
        "the refusal names the action set: {refusal}"
    );
    // A field the operation does not read is named.
    let colours = [[220, 40, 40, 255u8], [40, 200, 60, 255]];
    let folder = write_png_folder(dir.path(), "frames", &colours);
    let refusal = refused(
        dir.path(),
        json!({
            "action": "import",
            "source": folder.to_string_lossy(),
            "output": dir.join("x.edl").to_string_lossy(),
            "nonsense": 1,
        }),
    );
    assert!(
        refusal.contains("nonsense"),
        "the refusal names the field: {refusal}"
    );
    assert!(
        refusal.contains("does not read"),
        "the refusal explains itself: {refusal}"
    );
    // An export with neither a source nor a timeline says so.
    let refusal = refused(
        dir.path(),
        json!({"action": "export", "output": dir.join("x.apng").to_string_lossy()}),
    );
    assert!(
        refusal.contains("neither a source nor a timeline"),
        "the refusal names the missing material: {refusal}"
    );
    // A source that is not there is named.
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": dir.join("missing").to_string_lossy(),
            "output": dir.join("x.apng").to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("is not there"),
        "the refusal names the missing source: {refusal}"
    );
    // A folder that holds no picture is named.
    let empty = dir.join("empty");
    fs::create_dir_all(&empty).unwrap();
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": empty.to_string_lossy(),
            "output": dir.join("x.apng").to_string_lossy(),
        }),
    );
    assert!(
        refusal.contains("holds no PNG picture"),
        "the refusal names the empty folder: {refusal}"
    );
    // A frame range that reaches past the source is refused, and a range
    // that holds no frame is refused.
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": dir.join("past.apng").to_string_lossy(),
            "frame_end": 9,
        }),
    );
    assert!(
        refusal.contains("reaches past"),
        "the refusal names the range: {refusal}"
    );
    let refusal = refused(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": dir.join("hollow.apng").to_string_lossy(),
            "frame_start": 3,
            "frame_end": 1,
        }),
    );
    assert!(
        refusal.contains("holds no frame"),
        "the refusal names the empty range: {refusal}"
    );
    // None of the refusals wrote a file.
    assert!(!dir.join("x.apng").exists());
    assert!(!dir.join("x.edl").exists());
    assert!(!dir.join("past.apng").exists());
    assert!(!dir.join("hollow.apng").exists());
}

#[test]
fn the_settings_registry_carries_the_knobs() {
    let dir = scratch("apng-settings");
    let described = cli(dir.path(), &["--settings-describe"]);
    let keys = described
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|entry| entry["key"].as_str())
        .collect::<Vec<_>>();
    for knob in [
        "apng_animation",
        "apng_animation.frame_start",
        "apng_animation.frame_end",
        "apng_animation.frame_rate",
        "apng_animation.num_plays",
        "apng_animation.compression",
        "apng_animation.alpha",
        "apng_animation.blend",
        "apng_animation.disposal",
        "apng_animation.width",
        "apng_animation.height",
        "apng_animation.overwrite",
        "apng_animation.workers",
        "apng_animation.yolo",
    ] {
        assert!(keys.contains(&knob), "the registry must carry {knob}");
    }
    for entry in described.as_array().unwrap() {
        match entry["key"].as_str() {
            Some("apng_animation.frame_rate") => {
                assert_eq!(entry["type"], "text");
                assert_eq!(entry["unit"], "frames per second");
            }
            Some("apng_animation.num_plays") => {
                assert_eq!(entry["type"], "whole number");
                assert_eq!(entry["unit"], "count");
            }
            Some("apng_animation.compression") => {
                assert_eq!(entry["unit"], "choice");
            }
            Some("apng_animation.width") => {
                assert_eq!(entry["unit"], "pixels");
            }
            _ => {}
        }
    }

    // A knob the user sets in the registry reaches the job that runs next.
    let saved = cli(dir.path(), &["--settings-set", "apng_animation.frame_rate=12"]);
    assert_eq!(saved["key"], "apng_animation.frame_rate");
    assert_eq!(saved["value"].as_str(), Some("12"));
    let plays = cli(dir.path(), &["--settings-set", "apng_animation.num_plays=2"]);
    assert_eq!(plays["key"], "apng_animation.num_plays");
    assert_eq!(plays["value"].as_i64(), Some(2));
    let colours = [[220, 40, 40, 255u8], [40, 200, 60, 255]];
    let folder = write_png_folder(dir.path(), "frames", &colours);
    let output = dir.join("saved.apng");
    let receipt = operation(
        dir.path(),
        json!({
            "action": "export",
            "source": folder.to_string_lossy(),
            "output": output.to_string_lossy(),
            "compression": "stored",
        }),
    );
    assert_eq!(
        receipt["fps"], "12/1",
        "the job must take the rate the registry carries"
    );
    assert_eq!(
        receipt["num_plays"], 2,
        "the job must take the loop count the registry carries"
    );
    assert!(output.is_file());

    // The saved defaults of the operation read their own fields.
    let defaults = cli(
        dir.path(),
        &["--settings-set", r#"apng_animation={"blend":"source"}"#],
    );
    assert_eq!(defaults["key"], "apng_animation");

    // The paths and the action belong to each job, so a saved default may not
    // carry them.
    let rejected = process(dir.path())
        .args(["--settings-set", r#"apng_animation={"output":"x.apng"}"#])
        .output()
        .unwrap();
    assert_eq!(rejected.status.code(), Some(1));
    let refusal = String::from_utf8_lossy(&rejected.stderr).to_string();
    assert!(
        refusal.contains("output"),
        "the refusal names the field: {refusal}"
    );
    assert!(
        refusal.contains("not as a saved default"),
        "the refusal explains itself: {refusal}"
    );
}

#[test]
fn the_operation_is_served_over_rpc() {
    let dir = scratch("apng-rpc");
    let source = dir.join("clip.apng");
    fs::write(
        &source,
        build_apng(
            FIX_WIDTH as u32,
            FIX_HEIGHT as u32,
            3,
            &[
                (100, 1000, 0, 0, [255, 0, 0, 255]),
                (100, 1000, 0, 0, [0, 255, 0, 255]),
                (100, 1000, 0, 0, [0, 0, 255, 255]),
            ],
        ),
    )
    .unwrap();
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
        .find(|tool| tool["name"] == "apng_animation")
        .expect("the served surface must carry the APNG animation tool")
        .clone();
    assert_eq!(tool["inputSchema"]["additionalProperties"], false);
    let action = tool["inputSchema"]["properties"]["action"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect::<Vec<_>>();
    assert_eq!(action, ["import", "export"]);
    let props = &tool["inputSchema"]["properties"];
    assert_eq!(props["source"]["type"], "string");
    assert_eq!(props["output"]["type"], "string");
    assert_eq!(props["frame_rate"]["type"], "string");
    assert_eq!(props["num_plays"]["type"], "integer");
    assert_eq!(props["num_plays"]["minimum"], 0);
    assert_eq!(props["width"]["type"], "integer");
    assert_eq!(props["yolo"]["type"], "boolean");
    assert_eq!(
        props["compression"]["enum"],
        json!(["stored", "fixed", "dynamic"])
    );
    assert_eq!(props["alpha"]["enum"], json!(["keep", "opaque"]));
    assert_eq!(props["blend"]["enum"], json!(["source", "over"]));
    assert_eq!(
        props["disposal"]["enum"],
        json!(["none", "background", "previous"])
    );
    assert_eq!(props["timeline_text"]["type"], "string");
    assert_eq!(props["timeline_text"]["format"], "multiline");
    assert_eq!(props["sources"]["type"], json!(["object", "array"]));
    assert_eq!(props["sources"]["items"]["type"], "object");
    assert_eq!(
        props["sources"]["items"]["properties"]["reel"]["type"],
        "string"
    );

    // Strict validation refuses what the schema cannot carry before any media
    // is touched.
    for bad in [
        json!({"action": "probe", "output": dir.join("bad.apng").to_string_lossy()}),
        json!({"action": "export", "source": source.to_string_lossy(), "output": dir.join("bad.apng").to_string_lossy(), "compression": "cmyk"}),
        json!({"action": "export", "source": source.to_string_lossy(), "output": dir.join("bad.apng").to_string_lossy(), "colour_space": "srgb"}),
        json!({"action": "export", "source": source.to_string_lossy(), "output": dir.join("bad.apng").to_string_lossy(), "frame_rate": 10}),
    ] {
        let rejected = serve.call("apng_animation", bad.clone());
        assert_eq!(
            rejected["isError"], true,
            "the strict schema must refuse {bad}: {rejected}"
        );
    }

    // The served import writes its edit list and frame folder.
    let import = serve.structured(
        "apng_animation",
        json!({
            "action": "import",
            "source": source.to_string_lossy(),
            "output": dir.join("served.edl").to_string_lossy(),
            "frames_dir": dir.join("served-frames").to_string_lossy(),
        }),
    );
    assert_eq!(import["action"], "import");
    assert_eq!(import["frames"], 3);
    assert!(dir.join("served.edl").is_file());

    // The served export writes an animation that reads back at its rate.
    let output = dir.join("served.apng");
    let receipt = serve.structured(
        "apng_animation",
        json!({
            "action": "export",
            "source": dir.join("served-frames").to_string_lossy(),
            "output": output.to_string_lossy(),
            "frame_rate": "10",
            "num_plays": 1,
            "compression": "stored",
        }),
    );
    assert_eq!(receipt["action"], "export");
    assert_eq!(receipt["frames"], 3);
    assert_eq!(receipt["fps"], "10/1");
    assert!(output.is_file(), "the served job wrote its file");
    let apng = read_apng(&fs::read(&output).unwrap());
    assert_eq!(apng.num_frames, 3);
    assert_eq!(apng.num_plays, 1);
}

#[test]
fn the_operations_widget_declares_the_operation() {
    let source = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let widget: Value = serde_json::from_str(source).expect("the operations widget parses");
    let control = widget["controls"]["apng_animation"]
        .as_object()
        .expect("the operations widget must declare the APNG animation operation");
    assert_eq!(control["label"], "APNG animation");
    let actions: Vec<&str> = control["actions"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect();
    assert_eq!(actions, ["import", "export"]);
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|value| value.as_str())
        .collect();
    for field in [
        "source:path",
        "output:path",
        "timeline:path",
        "timeline_text:text",
        "sources:list:reel.text|path.path",
        "frame_start:uint",
        "frame_end:uint",
        "frame_rate:text",
        "num_plays:uint",
        "compression:choice:stored|fixed|dynamic",
        "alpha:choice:keep|opaque",
        "blend:choice:source|over",
        "disposal:choice:none|background|previous",
        "width:uint",
        "height:uint",
        "frames_dir:path",
        "overwrite:bool",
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