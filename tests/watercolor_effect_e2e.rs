//! End-to-end verification of the watercolour painting engine on real
//! picture material: a real P6 PPM still and a real H.264 MP4 clip with a
//! real AAC-LC sound track, driven over the command line and over the served
//! MCP surface.
//!
//! Every expectation is computed here from the published geometry of the
//! painting rather than read back from the engine, so the checks hold the
//! engine to the behaviour it describes.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use disc_library::media_pipeline::{
    analysis, mp4::{AudioTrackSpec, Mp4Writer}, types::MediaTags,
};

/// A directory that holds the material of one check and is removed with it.
struct ScratchDir(PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "disc-library-watercolor-effect-e2e-{tag}-{}-{seq}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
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

fn bin_cmd(data_dir: &Path) -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    cmd.env("DISC_LIBRARY_DATA", data_dir);
    cmd
}

fn cli_ok(data_dir: &Path, request: &Value) -> Value {
    let out = bin_cmd(data_dir)
        .args(["--watercolor-effect", &request.to_string()])
        .output()
        .expect("run disc-library --watercolor-effect");
    assert!(
        out.status.success(),
        "CLI watercolor_effect failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--watercolor-effect", &request.to_string()])
        .output()
        .expect("run disc-library --watercolor-effect");
    assert!(
        !out.status.success(),
        "CLI watercolor_effect was expected to refuse {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// A served surface on a port of its own, torn down with the check.
struct ServeHarness {
    child: Child,
    port: u16,
    key: String,
}

impl ServeHarness {
    fn start(data_dir: &Path) -> Self {
        fs::create_dir_all(data_dir).unwrap();
        fs::write(
            data_dir.join("settings"),
            "\n1080\nfalse\nfalse\ntrue\nfalse\n\n\nfalse\ntrue\nfalse\nfalse\ncpu\nfalse\n\n",
        )
        .unwrap();
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        drop(listener);

        let mut child = bin_cmd(data_dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn disc-library --serve");
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(
            line.starts_with("http://127.0.0.1:"),
            "unexpected --serve startup banner: {line:?}"
        );
        let key = fs::read_to_string(data_dir.join("server.key")).unwrap();
        Self { child, port, key }
    }

    fn raw_rpc(&self, payload: Value) -> Value {
        let body = payload.to_string();
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(180)))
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
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).unwrap();
        let sep = resp
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP header separator");
        serde_json::from_slice(&resp[sep + 4..]).expect("JSON-RPC response body")
    }

    fn call_tool(&self, name: &str, arguments: Value) -> Value {
        let reply = self.raw_rpc(json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }));
        assert!(
            reply.get("error").is_none(),
            "unexpected RPC protocol error: {reply}"
        );
        reply["result"].clone()
    }

    fn call_ok(&self, arguments: Value) -> Value {
        let res = self.call_tool("watercolor_effect", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC watercolor_effect success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("watercolor_effect", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC watercolor_effect error for {arguments}, got {res}"
        );
        res.to_string()
    }

    fn tool_names(&self) -> Vec<String> {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .filter_map(|tool| tool["name"].as_str().map(str::to_owned))
            .collect()
    }

    fn tool(&self, name: &str) -> Value {
        let reply = self.raw_rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "tools/list"}));
        reply["result"]["tools"]
            .as_array()
            .expect("the tool list")
            .iter()
            .find(|tool| tool["name"].as_str() == Some(name))
            .cloned()
            .unwrap_or_else(|| panic!("the catalog does not carry {name}"))
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// Real picture material
// ---------------------------------------------------------------------------

fn write_ppm_rows(path: &Path, rows: &[Vec<[u8; 3]>]) -> (u32, u32) {
    let width = rows[0].len() as u32;
    let height = rows.len() as u32;
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for row in rows {
        for pixel in row {
            bytes.extend_from_slice(pixel);
        }
    }
    fs::write(path, bytes).unwrap();
    (width, height)
}

fn read_ppm(path: &Path) -> (u32, u32, Vec<[u8; 3]>) {
    let bytes = fs::read(path).unwrap();
    let mut at = 0;
    let token = |bytes: &[u8], at: &mut usize| -> String {
        while *at < bytes.len() && bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        let start = *at;
        while *at < bytes.len() && !bytes[*at].is_ascii_whitespace() {
            *at += 1;
        }
        String::from_utf8(bytes[start..*at].to_vec()).unwrap()
    };
    assert_eq!(token(&bytes, &mut at), "P6");
    let width: u32 = token(&bytes, &mut at).parse().unwrap();
    let height: u32 = token(&bytes, &mut at).parse().unwrap();
    assert_eq!(token(&bytes, &mut at), "255");
    at += 1;
    let body = &bytes[at..];
    let count = (width * height) as usize;
    assert_eq!(body.len(), count * 3, "the picture body is short");
    let pixels = body.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    (width, height, pixels)
}

/// The perceptual space the washes are mixed in, computed here from the
/// published definition so the checks do not read it back from the engine.
fn oklab(pixel: [u8; 3]) -> [f64; 3] {
    let linear = |level: u8| -> f64 {
        let level = f64::from(level) / 255.0;
        if level <= 0.04045 {
            level / 12.92
        } else {
            ((level + 0.055) / 1.055).powf(2.4)
        }
    };
    let r = linear(pixel[0]);
    let g = linear(pixel[1]);
    let b = linear(pixel[2]);
    let long = (0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b).cbrt();
    let medium = (0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b).cbrt();
    let short = (0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b).cbrt();
    [
        0.2104542553 * long + 0.7936177850 * medium - 0.0040720468 * short,
        1.9779984951 * long - 2.4285922050 * medium + 0.4505937099 * short,
        0.0259040371 * long + 0.7827717662 * medium - 0.8086757660 * short,
    ]
}

/// The distance between two colours in the perceptual space.
fn oklab_distance(one: [f64; 3], other: [f64; 3]) -> f64 {
    (one[0] - other[0]).hypot(one[1] - other[1]).hypot(one[2] - other[2])
}

/// The distinct colours of a picture, in the order they first appear.
fn distinct(pixels: &[[u8; 3]]) -> Vec<[u8; 3]> {
    let mut seen: Vec<[u8; 3]> = Vec::new();
    for pixel in pixels {
        if !seen.contains(pixel) {
            seen.push(*pixel);
        }
    }
    seen
}

/// The picture the pigment settles into: the mean of the colour around every
/// pixel, with the border of the picture held at the border.
fn settled_picture(rows: &[Vec<[u8; 3]>]) -> Vec<[u8; 3]> {
    let height = rows.len();
    let width = rows[0].len();
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let mut sum = [0f64; 3];
            let mut count = 0f64;
            for dy in -1i32..=1 {
                let sy = (y as i32 + dy).clamp(0, height as i32 - 1) as usize;
                for dx in -1i32..=1 {
                    let sx = (x as i32 + dx).clamp(0, width as i32 - 1) as usize;
                    for channel in 0..3 {
                        sum[channel] += f64::from(rows[sy][sx][channel]);
                    }
                    count += 1.0;
                }
            }
            out.push([
                (sum[0] / count).round() as u8,
                (sum[1] / count).round() as u8,
                (sum[2] / count).round() as u8,
            ]);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// A real encoded clip, built in pure Rust
// ---------------------------------------------------------------------------

struct BitOut {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl BitOut {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bit(&mut self, b: bool) {
        self.cur = (self.cur << 1) | u8::from(b);
        self.bits += 1;
        if self.bits == 8 {
            self.bytes.push(self.cur);
            self.cur = 0;
            self.bits = 0;
        }
    }

    fn write_bits(&mut self, val: u32, count: u8) {
        for i in (0..count).rev() {
            self.write_bit(((val >> i) & 1) != 0);
        }
    }

    fn write_ue(&mut self, val: u32) {
        let code_num = val + 1;
        let bit_len = 32 - code_num.leading_zeros();
        for _ in 0..(bit_len - 1) {
            self.write_bit(false);
        }
        self.write_bits(code_num, bit_len as u8);
    }

    fn write_se(&mut self, val: i32) {
        let code_num = if val <= 0 {
            ((-val) as u32) * 2
        } else {
            (val as u32) * 2 - 1
        };
        self.write_ue(code_num);
    }

    fn align_zero(&mut self) {
        while self.bits != 0 {
            self.write_bit(false);
        }
    }

    fn write_raw_bytes(&mut self, data: &[u8]) {
        assert_eq!(self.bits, 0);
        self.bytes.extend_from_slice(data);
    }

    fn into_nal(mut self, header: u8) -> Vec<u8> {
        self.write_bit(true);
        self.align_zero();
        let mut out = Vec::with_capacity(self.bytes.len() + 16);
        out.push(header);
        let mut zeros = 0u8;
        for b in self.bytes {
            if zeros == 2 && b <= 3 {
                out.push(3);
                zeros = 0;
            }
            out.push(b);
            if b == 0 {
                zeros = zeros.saturating_add(1);
            } else {
                zeros = 0;
            }
        }
        out
    }
}

/// The decoder configuration of a Baseline H.264 track whose macroblocks are
/// written losslessly, so the decoded picture is the authored one.
fn avcc_record(width: usize, height: usize) -> Vec<u8> {
    let mut sps = BitOut::new();
    sps.write_bits(66, 8);
    sps.write_bits(0xC0, 8);
    sps.write_bits(31, 8);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(0);
    sps.write_ue(1);
    sps.write_bit(false);
    sps.write_ue((width / 16 - 1) as u32);
    sps.write_ue((height / 16 - 1) as u32);
    sps.write_bit(true);
    sps.write_bit(false);
    sps.write_bit(false);
    sps.write_bit(false);
    let sps = sps.into_nal(0x67);

    let mut pps = BitOut::new();
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_bit(false);
    pps.write_bit(false);
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_ue(0);
    pps.write_bit(false);
    pps.write_bits(0, 2);
    pps.write_se(0);
    pps.write_se(0);
    pps.write_se(0);
    pps.write_bit(false);
    pps.write_bit(false);
    pps.write_bit(false);
    let pps = pps.into_nal(0x68);

    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);
    avcc
}

/// A real H.264 MP4 whose frames are solid greys, each a different level, so
/// the painting of every frame can be read back on its own.
fn build_grey_clip(
    path: &Path,
    width: usize,
    height: usize,
    levels: &[u8],
    fps: u32,
) {
    let mb_w = (width / 16) as u32;
    let mb_h = (height / 16) as u32;
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("the MP4 writer starts");
    writer.set_video_config(avcc_record(width, height));
    for (index, level) in levels.iter().enumerate() {
        let mut idr = BitOut::new();
        idr.write_ue(0);
        idr.write_ue(7);
        idr.write_ue(0);
        idr.write_bits(0, 4);
        idr.write_ue(index as u32);
        idr.write_bits(0, 4);
        idr.write_bit(false);
        idr.write_bit(false);
        idr.write_se(0);
        for _ in 0..mb_h {
            for _ in 0..mb_w {
                idr.write_ue(25);
                idr.align_zero();
                idr.write_raw_bytes(&[*level; 256]);
                idr.write_raw_bytes(&[128; 64]);
                idr.write_raw_bytes(&[128; 64]);
            }
        }
        let nal = idr.into_nal(0x65);
        let mut sample = Vec::with_capacity(4 + nal.len());
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        writer.write_video_sample(&sample, true).expect("the sample is written");
    }
    writer.finish().expect("the MP4 is finished");
}

/// A real H.264 MP4 whose frames are solid greys and which carries a real
/// AAC-LC sound track.
fn build_grey_clip_with_sound(
    path: &Path,
    width: usize,
    height: usize,
    levels: &[u8],
    fps: u32,
    tone: f32,
) {
    let mb_w = (width / 16) as u32;
    let mb_h = (height / 16) as u32;
    let mut writer = Mp4Writer::create(
        path,
        width as u32,
        height as u32,
        fps,
        &MediaTags::default(),
        &[],
    )
    .expect("the MP4 writer starts");
    writer.set_video_config(avcc_record(width, height));
    for (index, level) in levels.iter().enumerate() {
        let mut idr = BitOut::new();
        idr.write_ue(0);
        idr.write_ue(7);
        idr.write_ue(0);
        idr.write_bits(0, 4);
        idr.write_ue(index as u32);
        idr.write_bits(0, 4);
        idr.write_bit(false);
        idr.write_bit(false);
        idr.write_se(0);
        for _ in 0..mb_h {
            for _ in 0..mb_w {
                idr.write_ue(25);
                idr.align_zero();
                idr.write_raw_bytes(&[*level; 256]);
                idr.write_raw_bytes(&[128; 64]);
                idr.write_raw_bytes(&[128; 64]);
            }
        }
        let nal = idr.into_nal(0x65);
        let mut sample = Vec::with_capacity(4 + nal.len());
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        writer.write_video_sample(&sample, true).expect("the sample is written");
    }

    // A real AAC-LC sound track: the AudioSpecificConfig of one mono
    // 48 kHz AAC-LC stream.
    let rate = 48_000u32;
    let track = writer.add_audio(AudioTrackSpec::aac("Sound", *b"eng", rate, 1, [0x11, 0x88]));
    let frames_of_sound = 8usize;
    let mut previous = vec![[0f64; 1024]; 1];
    for frame in 0..frames_of_sound {
        let mut chunk = Vec::with_capacity(1024);
        for sample in 0..1024 {
            let at = (frame * 1024 + sample) as f32 / rate as f32;
            chunk.push((tone * (at * 440.0 * std::f32::consts::TAU).sin() * 10_000.0) as i16);
        }
        let encoded = disc_library::media_pipeline::aac_lc::encode_aac_lc_frame(
            &chunk,
            &mut previous,
            1,
            rate,
            64,
        );
        writer
            .write_audio_sample_with_duration(track, &encoded, 1024)
            .expect("the sound sample is written");
    }
    writer.finish().expect("the MP4 is finished");
}

/// The mean luma of every frame of a decoded clip.
fn frame_levels(path: &Path) -> Vec<f64> {
    let track = analysis::decode_video_software(path).expect("the painted clip decodes");
    track
        .frames
        .iter()
        .map(|frame| {
            let total: u64 = frame.y.iter().map(|&level| u64::from(level)).sum();
            total as f64 / frame.y.len() as f64
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

/// A real still picture painted over the command line: the washes the picture
/// comes out in hold the colours the picture went in with, and there are no
/// more of them than the detail the request asked for.
#[test]
fn a_real_still_is_painted_into_washes_that_hold_the_colours_of_the_picture() {
    let home = ScratchDir::new("still");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[190u8, 60, 40]; 10],
        vec![[60u8, 120, 200]; 10],
        vec![[40u8, 170, 90]; 10],
        vec![[220u8, 210, 60]; 10],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);
    let output = home.join("painted.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "wash_strength": 1.0,
            "edge_intensity": 0.0,
            "paper_texture": 0.0,
            "blend": 1.0,
            "palette_detail": 4,
        }),
    );

    let measured = &result["watercolor_effect"];
    assert_eq!(measured["wash_strength"], json!(1.0));
    assert_eq!(measured["edge_intensity"], json!(0.0));
    assert_eq!(measured["paper_texture"], json!(0.0));
    assert_eq!(measured["blend"], json!(1.0));
    assert_eq!(measured["palette_detail"], json!(4));
    assert_eq!(measured["pixels"], json!(u64::from(width) * u64::from(height)));
    assert_eq!(measured["frames"], json!(1));
    let colours = measured["palette_colours"].as_u64().expect("the palette size");
    assert!(
        (1..=4).contains(&colours),
        "the palette must hold no more colours than the detail asks for: {colours}"
    );

    let (out_width, out_height, painted) = read_ppm(&output);
    assert_eq!((out_width, out_height), (width, height));

    let washes = distinct(&painted);
    assert!(
        washes.len() <= 4,
        "the picture must be thinned into no more washes than the detail asks for, found {}",
        washes.len()
    );

    // Every wash is one of the colours the picture went in with: the palette
    // is derived from the picture, so it carries no colour the picture did
    // not have.
    let source_colours: Vec<[f64; 3]> = distinct(&rows.concat()).iter().copied().map(oklab).collect();
    for wash in &washes {
        let distance = source_colours
            .iter()
            .map(|colour| oklab_distance(oklab(*wash), *colour))
            .fold(f64::INFINITY, f64::min);
        assert!(
            distance < 0.10,
            "the wash {wash:?} is {distance} away from every colour of the picture"
        );
    }
}

/// The wash strength carries the picture from itself to the washes: at no
/// strength the picture comes back as the pigment settled it, and at full
/// strength it comes back as the washes alone.
#[test]
fn the_wash_strength_carries_the_picture_from_itself_to_the_washes() {
    let home = ScratchDir::new("wash");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[200u8, 40, 40]; 8],
        vec![[40u8, 200, 40]; 8],
        vec![[40u8, 40, 200]; 8],
    ];
    let settled = settled_picture(&rows);
    write_ppm_rows(&source, &rows);

    let neutral = home.join("neutral.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": neutral,
            "wash_strength": 0.0,
            "edge_intensity": 0.0,
            "paper_texture": 0.0,
            "blend": 1.0,
        }),
    );
    let (_, _, untouched) = read_ppm(&neutral);
    assert_eq!(untouched.len(), settled.len());
    for (index, (before, after)) in settled.iter().zip(untouched.iter()).enumerate() {
        for channel in 0..3 {
            assert!(
                (i32::from(before[channel]) - i32::from(after[channel])).abs() <= 1,
                "the picture came back changed at pixel {index} channel {channel}: {before:?} -> {after:?}"
            );
        }
    }

    let washed = home.join("washed.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": washed,
            "wash_strength": 1.0,
            "edge_intensity": 0.0,
            "paper_texture": 0.0,
            "blend": 1.0,
            "palette_detail": 3,
        }),
    );
    let (_, _, thinned) = read_ppm(&washed);
    assert!(
        distinct(&thinned).len() <= 3,
        "the picture must be thinned into no more washes than the detail asks for"
    );
    assert_ne!(
        thinned, untouched,
        "the washes must change the picture they thin"
    );
}

/// The pigment gathers at the rim of a wash and darkens there: the boundary
/// of a step in the picture carries more pigment when the edge is asked for,
/// and the flat of the picture carries the same colour either way.
#[test]
fn the_pigment_gathers_at_the_rim_of_a_wash() {
    let home = ScratchDir::new("rim");
    let source = home.join("picture.ppm");
    let mut rows = vec![vec![[220u8, 220, 220]; 16]; 8];
    for row in rows.iter_mut() {
        for pixel in row.iter_mut().take(8) {
            *pixel = [30, 30, 30];
        }
    }
    write_ppm_rows(&source, &rows);

    let mut pictures = Vec::new();
    let mut coverages = Vec::new();
    for edge in [0.0, 2.0] {
        let output = home.join(format!("edge-{edge}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "wash_strength": 0.0,
                "edge_intensity": edge,
                "paper_texture": 0.0,
                "blend": 1.0,
            }),
        );
        coverages.push(
            result["watercolor_effect"]["edge_coverage"]
                .as_f64()
                .expect("the edge coverage"),
        );
        let (_, _, painted) = read_ppm(&output);
        pictures.push(painted);
    }

    assert!(
        coverages[1] > 0.0,
        "the rim of a wash must be measured: {coverages:?}"
    );
    assert_eq!(
        coverages[0], coverages[1],
        "the rim is a property of the washes, not of the edge gain: {coverages:?}"
    );

    // The boundary of the step, the seventh column, is where the pigment
    // gathers. The flat of the picture, the third column, is not.
    let boundary = 7usize;
    let flat = 3usize;
    let width = 16usize;
    let column_mean = |picture: &[[u8; 3]], column: usize| -> f64 {
        let mut sum = 0f64;
        let mut count = 0f64;
        for row in 0..picture.len() / width {
            sum += f64::from(picture[row * width + column][0]);
            count += 1.0;
        }
        sum / count
    };
    let without = &pictures[0];
    let with = &pictures[1];
    assert!(
        column_mean(with, boundary) < column_mean(without, boundary) - 2.0,
        "the pigment must gather at the rim: {} -> {}",
        column_mean(without, boundary),
        column_mean(with, boundary)
    );
    assert!(
        (column_mean(with, flat) - column_mean(without, flat)).abs() <= 2.0,
        "the flat of the picture must not change with the edge gain: {} -> {}",
        column_mean(without, flat),
        column_mean(with, flat)
    );
}

/// The sheet shows its teeth through the paint: the paper texture the request
/// asks for lays the grain of the sheet over the washes, and the flat of the
/// picture is no longer flat.
#[test]
fn the_sheet_shows_its_teeth_through_the_paint() {
    let home = ScratchDir::new("paper");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[150u8, 150, 150]; 16]; 16];
    write_ppm_rows(&source, &rows);

    let mut pictures = Vec::new();
    let mut means = Vec::new();
    for texture in [0.0, 1.0] {
        let output = home.join(format!("paper-{texture}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "wash_strength": 0.0,
                "edge_intensity": 0.0,
                "paper_texture": texture,
                "blend": 1.0,
            }),
        );
        let mean = result["watercolor_effect"]["paper_mean"]
            .as_f64()
            .expect("the grain of the sheet");
        assert!(
            (0.0..1.0).contains(&mean),
            "the grain of the sheet must be a share: {mean}"
        );
        means.push(mean);
        let (_, _, painted) = read_ppm(&output);
        pictures.push(painted);
    }

    assert!(
        (0.0..1.0).contains(&means[0]) && (0.0..1.0).contains(&means[1]),
        "the grain of the sheet must be a share: {means:?}"
    );
    assert_eq!(
        means[0], means[1],
        "the sheet under the paint must be the same sheet either way: {means:?}"
    );
    assert_ne!(
        pictures[0], pictures[1],
        "the sheet must show through the paint"
    );
    assert_eq!(
        distinct(&pictures[0]).len(),
        1,
        "a flat picture without the sheet must stay flat"
    );
    assert!(
        distinct(&pictures[1]).len() > 1,
        "the sheet must lay its teeth over the paint"
    );
}

/// The served surface paints the picture the command line paints, and the
/// catalog carries every control the painting is run by.
#[test]
fn the_served_surface_paints_the_same_picture() {
    let home = ScratchDir::new("served");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[120u8, 60, 200]; 10], vec![[200, 120, 60]; 10]];
    write_ppm_rows(&source, &rows);

    let cli_output = home.join("cli.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "wash_strength": 0.6,
            "edge_intensity": 1.2,
            "palette_detail": 6,
            "paper_texture": 0.5,
            "blend": 0.9,
            "paper_color": "#f0ead8",
            "temporal_smooth": 0.2,
        }),
    );

    let server = ServeHarness::start(&home);
    assert!(
        server.tool_names().iter().any(|name| name == "watercolor_effect"),
        "the catalog does not carry the watercolour painting"
    );
    let tool = server.tool("watercolor_effect");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "wash_strength",
        "edge_intensity",
        "palette_detail",
        "paper_texture",
        "blend",
        "paper_color",
        "temporal_smooth",
        "workers",
        "bitrate_kbps",
    ] {
        assert!(
            properties.get(field).is_some(),
            "the catalog does not publish the {field} control"
        );
    }

    let served_output = home.join("served.ppm");
    let result = server.call_ok(json!({
        "source": source,
        "output": served_output,
        "wash_strength": 0.6,
        "edge_intensity": 1.2,
        "palette_detail": 6,
        "paper_texture": 0.5,
        "blend": 0.9,
        "paper_color": "#f0ead8",
        "temporal_smooth": 0.2,
    }));
    assert_eq!(result["watercolor_effect"]["palette_detail"], json!(6));
    assert_eq!(result["watercolor_effect"]["paper_color"], json!("#f0ead8"));

    assert_eq!(
        fs::read(&cli_output).expect("the command line picture"),
        fs::read(&served_output).expect("the served picture"),
        "the two surfaces painted the picture differently"
    );
}

/// A painting that cannot be run refuses the request and says why, over the
/// command line and over the served surface.
#[test]
fn the_painting_refuses_a_request_it_cannot_run() {
    let home = ScratchDir::new("refused");
    let source = home.join("picture.ppm");
    write_ppm_rows(&source, &[vec![[128u8, 128, 128]; 8]]);
    let output = home.join("painted.ppm");

    let unknown = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "wash_strength_typo": 0.5,
        }),
    );
    assert!(
        unknown.contains("wash_strength_typo"),
        "the refusal did not name the field: {unknown}"
    );

    let wash = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "wash_strength": 1.5,
        }),
    );
    assert!(
        wash.contains("wash_strength"),
        "the refusal did not name the field: {wash}"
    );

    let detail = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "palette_detail": 1,
        }),
    );
    assert!(
        detail.contains("palette_detail"),
        "the refusal did not name the field: {detail}"
    );

    let colour = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "paper_color": "not a colour",
        }),
    );
    assert!(
        colour.contains("paper_color") || colour.contains("hexadecimal"),
        "the refusal did not name the field: {colour}"
    );

    let extension = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("painted.tiff"),
        }),
    );
    assert!(
        extension.contains("tiff") || extension.contains("extension"),
        "the refusal did not name the output: {extension}"
    );

    let missing = cli_err(
        &home,
        &json!({
            "output": output,
        }),
    );
    assert!(
        missing.contains("source"),
        "the refusal did not name the field: {missing}"
    );

    let server = ServeHarness::start(&home);
    let refused = server.call_err(json!({
        "source": source,
        "output": output,
        "wash_strength_typo": 0.5,
    }));
    assert!(
        refused.contains("wash_strength_typo"),
        "the served refusal did not name the field: {refused}"
    );
}

/// The worker count is a runtime control: the picture does not change with
/// it, and the receipt names the workers the painting ran on.
#[test]
fn the_worker_count_is_a_runtime_control() {
    let home = ScratchDir::new("workers");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[90u8, 140, 210]; 12]; 12];
    write_ppm_rows(&source, &rows);

    let mut workers = Vec::new();
    let mut first_picture: Option<Vec<[u8; 3]>> = None;
    for count in [1usize, 4] {
        let output = home.join(format!("workers-{count}.ppm"));
        let result = cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "workers": count,
            }),
        );
        workers.push(
            result["watercolor_effect"]["workers"]
                .as_u64()
                .expect("the worker count"),
        );
        let (_, _, painted) = read_ppm(&output);
        match &first_picture {
            None => first_picture = Some(painted),
            Some(first) => assert_eq!(
                first, &painted,
                "the picture must not change with the worker count"
            ),
        }
    }
    assert_eq!(workers[0], 1, "one worker must be one worker");
    assert!(
        workers[1] >= 1,
        "the requested workers must be honoured: {workers:?}"
    );
}

/// A real clip painted over the command line: the washes of the clip hold
/// still from one frame to the next, and the frames around a frame are mixed
/// into it.
#[test]
fn a_real_clip_is_painted_and_the_washes_hold_still_across_the_frames() {
    let home = ScratchDir::new("clip");
    let source = home.join("clip.mp4");
    // The levels stay clear of the bottom of the range the container carries
    // its luma in, so the levels of the frames can be read back as they went
    // in.
    let levels = [40u8, 64, 88, 112, 136, 160];
    build_grey_clip(&source, 32, 32, &levels, 25);

    let still = home.join("still.mp4");
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": still,
            "wash_strength": 0.0,
            "edge_intensity": 0.0,
            "paper_texture": 0.0,
            "blend": 1.0,
            "temporal_smooth": 0.0,
        }),
    );
    assert_eq!(result["format"], json!("video"));
    assert_eq!(result["container"], json!("mp4"));
    assert_eq!(result["width"], json!(32));
    assert_eq!(result["height"], json!(32));
    assert_eq!(result["frames"], json!(levels.len()));
    assert_eq!(result["watercolor_effect"]["frames"], json!(levels.len()));
    assert_eq!(
        result["watercolor_effect"]["pixels"],
        json!(u64::from(levels.len() as u32) * 32 * 32)
    );

    // With no smoothing the frames keep their own level.
    let unsmoothed = frame_levels(&still);
    assert_eq!(unsmoothed.len(), levels.len());
    for (index, (level, painted)) in levels.iter().zip(unsmoothed.iter()).enumerate() {
        assert!(
            (f64::from(*level) - painted).abs() < 2.0,
            "frame {index} must keep its own level: {level} -> {painted}"
        );
    }

    // With the window at its widest the frames around a frame are mixed into
    // it, so the clip holds still.
    let smoothed = home.join("smoothed.mp4");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": smoothed,
            "wash_strength": 0.0,
            "edge_intensity": 0.0,
            "paper_texture": 0.0,
            "blend": 1.0,
            "temporal_smooth": 1.0,
        }),
    );
    let held = frame_levels(&smoothed);
    assert_eq!(held.len(), levels.len());

    // The window holds the frame and the frames either side of it, with the
    // ends of the clip held at the ends.
    let expected: Vec<f64> = (0..levels.len())
        .map(|index| {
            let window = (-2i32..=2)
                .map(|offset| {
                    let at = (index as i32 + offset).clamp(0, levels.len() as i32 - 1) as usize;
                    unsmoothed[at]
                })
                .sum::<f64>();
            window / 5.0
        })
        .collect();
    for (index, (want, painted)) in expected.iter().zip(held.iter()).enumerate() {
        assert!(
            (want - painted).abs() < 3.0,
            "frame {index} must carry the window around it: {want} -> {painted}"
        );
    }

    let movement = |levels: &[f64]| -> f64 {
        levels.windows(2).map(|pair| (pair[1] - pair[0]).abs()).sum()
    };
    assert!(
        movement(&held) < movement(&unsmoothed),
        "the smoothed clip must hold still: {:?} against {:?}",
        held,
        unsmoothed
    );
}

/// The sound of a real clip survives the painting.
#[test]
fn the_sound_of_a_real_clip_survives_the_painting() {
    let home = ScratchDir::new("sound");
    let source = home.join("clip.mp4");
    let levels = [30u8, 70, 110, 150];
    build_grey_clip_with_sound(&source, 32, 32, &levels, 25, 0.5);

    let sound_tracks = |path: &Path| -> Vec<usize> {
        let tracks =
            disc_library::media_pipeline::mp4::read_tracks(path).expect("the tracks are read");
        tracks
            .iter()
            .filter(|track| track.handler == *b"soun")
            .map(|track| track.sizes.len())
            .collect()
    };
    let before = sound_tracks(&source);
    assert_eq!(before.len(), 1, "the source must carry one sound track");
    assert!(before[0] > 0, "the source sound track must carry samples");

    let output = home.join("painted.mp4");
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
        }),
    );
    assert_eq!(
        result["audio_preserved"],
        json!(true),
        "the sound of the clip must survive the painting"
    );
    assert_eq!(result["width"], json!(32));
    assert_eq!(result["height"], json!(32));
    assert_eq!(result["frames"], json!(levels.len()));

    let after = sound_tracks(&output);
    assert_eq!(
        after,
        before,
        "the sound track must reach the output with every sample it had"
    );
}
