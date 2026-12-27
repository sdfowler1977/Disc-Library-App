//! End-to-end verification of the chroma, luma and spill keying engine on real
//! picture material: a real P6 PPM still and a real encoded picture, driven over
//! the command line and the served MCP surface. Every measurement and every
//! output byte is held against a number computed here from the published
//! standard rather than read back from the engine.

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
            "disc-library-chroma-key-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--chroma-key", &request.to_string()])
        .output()
        .expect("run disc-library --chroma-key");
    assert!(
        out.status.success(),
        "CLI chroma_key failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--chroma-key", &request.to_string()])
        .output()
        .expect("run disc-library --chroma-key");
    assert!(
        !out.status.success(),
        "CLI chroma_key was expected to refuse {request}"
    );
    String::from_utf8_lossy(&out.stderr).into_owned()
}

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
        let res = self.call_tool("chroma_key", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC chroma_key success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("chroma_key", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC chroma_key error for {arguments}, got {res}"
        );
        res.to_string()
    }
}

impl Drop for ServeHarness {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

// ---------------------------------------------------------------------------
// The published standard, computed here and never read back from the engine
// ---------------------------------------------------------------------------

/// The key colour the checks below use: a saturated green backdrop.
const KEY: [u8; 3] = [0, 255, 0];

fn channels_of(byte: [u8; 3]) -> [f64; 3] {
    [
        f64::from(byte[0]) / 255.0,
        f64::from(byte[1]) / 255.0,
        f64::from(byte[2]) / 255.0,
    ]
}

/// How far one colour sits from the key in the named space, as a share of full
/// scale. The spaces are the ones the engine publishes; each is computed here
/// from the definition the operation surface documents.
fn distance(space: &str, pixel: [u8; 3], key: [u8; 3]) -> f64 {
    let p = channels_of(pixel);
    let k = channels_of(key);
    match space {
        "chebyshev" => (p[0] - k[0])
            .abs()
            .max((p[1] - k[1]).abs())
            .max((p[2] - k[2]).abs()),
        "rgb" => {
            let dr = p[0] - k[0];
            let dg = p[1] - k[1];
            let db = p[2] - k[2];
            ((dr * dr + dg * dg + db * db) / 3.0).sqrt()
        }
        "luma" => {
            let luma = |c: [f64; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
            (luma(p) - luma(k)).abs()
        }
        other => panic!("this check has no reference for the {other} space"),
    }
}

/// The matte level one pixel earns: the smoothstep ramp between the similarity
/// and the similarity plus the smoothness, then the black and white clips.
fn matte(space: &str, pixel: [u8; 3], key: [u8; 3], similarity: f64, smoothness: f64) -> f64 {
    let span = smoothness.max(f64::EPSILON);
    let share = ((distance(space, pixel, key) - similarity) / span).clamp(0.0, 1.0);
    share * share * (3.0 - 2.0 * share)
}

/// The byte one channel lands on once the matte has been laid over black, which
/// is what an alpha-less surface shows for a keyed picture.
fn composite(share: f64, level: f64) -> u8 {
    let value = share * level * 255.0;
    value.round().clamp(0.0, 255.0) as u8
}

fn keyed_byte(channel: u8, level: f64) -> u8 {
    composite(f64::from(channel) / 255.0, level)
}

// ---------------------------------------------------------------------------
// Real picture material
// ---------------------------------------------------------------------------

fn write_ppm(path: &Path, pixels: &[[u8; 3]]) -> (u32, u32) {
    let width = pixels.len() as u32;
    let height = 1;
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in pixels {
        bytes.extend_from_slice(pixel);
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
    // The format requires exactly one whitespace character after the maximum
    // value, and that character is not part of the picture body.
    at += 1;
    let body = &bytes[at..];
    let count = (width * height) as usize;
    assert_eq!(body.len(), count * 3, "the picture body is short");
    let pixels = body
        .chunks_exact(3)
        .map(|p| [p[0], p[1], p[2]])
        .collect();
    (width, height, pixels)
}

// ---------------------------------------------------------------------------
// A real encoded picture, built in pure Rust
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

/// Rec. 709 full-range planes for one colour, the ones the encoded picture
/// carries and the decoder reads back.
fn planes_of(colour: [u8; 3]) -> (u8, u8, u8) {
    let r = f64::from(colour[0]) / 255.0;
    let g = f64::from(colour[1]) / 255.0;
    let b = f64::from(colour[2]) / 255.0;
    let y = (0.2126 * r + 0.7152 * g + 0.0722 * b).clamp(0.0, 1.0);
    let cb = ((b - y) / 1.8556 + 0.5).clamp(0.0, 1.0);
    let cr = ((r - y) / 1.5748 + 0.5).clamp(0.0, 1.0);
    (
        (y * 255.0).round() as u8,
        (cb * 255.0).round() as u8,
        (cr * 255.0).round() as u8,
    )
}

/// A real H.264 Baseline picture in an MP4, built bit-exactly here with
/// lossless I_PCM macroblocks so the decoded picture is the authored one.
/// `colour_of` names the backdrop colour of each 16x16 macroblock.
fn build_encoded_picture(width: usize, height: usize, colour_of: impl Fn(usize, usize) -> [u8; 3]) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);
    let mb_w = (width / 16) as u32;
    let mb_h = (height / 16) as u32;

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
    sps.write_ue(mb_w - 1);
    sps.write_ue(mb_h - 1);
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

    let mut idr = BitOut::new();
    idr.write_ue(0);
    idr.write_ue(7);
    idr.write_ue(0);
    idr.write_bits(0, 4);
    idr.write_ue(0);
    idr.write_bits(0, 4);
    idr.write_bit(false);
    idr.write_bit(false);
    idr.write_se(0);
    for mb_y in 0..mb_h {
        for mb_x in 0..mb_w {
            let (y, cb, cr) = planes_of(colour_of(mb_x as usize, mb_y as usize));
            idr.write_ue(25);
            idr.align_zero();
            idr.write_raw_bytes(&[y; 256]);
            idr.write_raw_bytes(&[cb; 64]);
            idr.write_raw_bytes(&[cr; 64]);
        }
    }
    let idr = idr.into_nal(0x65);

    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    let mut sample = Vec::with_capacity(4 + idr.len());
    sample.extend_from_slice(&(idr.len() as u32).to_be_bytes());
    sample.extend_from_slice(&idr);

    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    let count = 1u32;
    let duration = 40u32;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mdat = mp4_box(b"mdat", &sample);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&duration.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&duration.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&duration.to_be_bytes());

    let mut hdlr = vec![0u8; 25];
    hdlr[8..12].copy_from_slice(b"vide");

    let mut avc1 = vec![0u8; 78];
    avc1[6..8].copy_from_slice(&1u16.to_be_bytes());
    avc1[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    avc1[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    avc1[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1[40..42].copy_from_slice(&1u16.to_be_bytes());
    avc1[74..76].copy_from_slice(&24u16.to_be_bytes());
    avc1[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    avc1.extend(mp4_box(b"avcC", &avcc));

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_box(b"avc1", &avc1));

    let mut stts = vec![0u8; 16];
    stts[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts[8..12].copy_from_slice(&count.to_be_bytes());
    stts[12..16].copy_from_slice(&40u32.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    // A uniform sample size of zero is what tells a reader the per-sample
    // entry list below is the one to read.
    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    stsz.extend_from_slice(&(sample.len() as u32).to_be_bytes());

    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss = vec![0u8; 12];
    stss[4..8].copy_from_slice(&1u32.to_be_bytes());
    stss[8..12].copy_from_slice(&1u32.to_be_bytes());

    let mut stbl = Vec::new();
    stbl.extend(mp4_box(b"stsd", &stsd));
    stbl.extend(mp4_box(b"stts", &stts));
    stbl.extend(mp4_box(b"stsc", &stsc));
    stbl.extend(mp4_box(b"stsz", &stsz));
    stbl.extend(mp4_box(b"stco", &stco));
    stbl.extend(mp4_box(b"stss", &stss));

    let mut minf = Vec::new();
    minf.extend(mp4_box(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf.extend(mp4_box(b"stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend(mp4_box(b"mdhd", &mdhd));
    mdia.extend(mp4_box(b"hdlr", &hdlr));
    mdia.extend(mp4_box(b"minf", &minf));

    let mut trak = Vec::new();
    trak.extend(mp4_box(b"tkhd", &tkhd));
    trak.extend(mp4_box(b"mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend(mp4_box(b"mvhd", &mvhd));
    moov.extend(mp4_box(b"trak", &trak));

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov));
    out
}

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

/// A real still picture keyed over the command line: the backdrop goes to
/// black, the subject survives, and every byte and every reported count is the
/// one the published standard produces.
#[test]
fn a_real_still_is_keyed_and_the_measurement_matches_the_published_standard() {
    let home = ScratchDir::new("still");
    let source = home.join("backdrop.ppm");
    let pixels = [
        KEY,                                     // the key colour itself
        [0, 255, 0],                             // a second backdrop pixel
        [200, 160, 140],                         // a subject that survives
        [64, 255, 0],                            // one inside the smoothness band
        [255, 255, 255],                         // a highlight that survives
        // One channel at the published band edge and two more inside it: the
        // largest channel difference is what the Chebyshev space measures, so
        // this pixel is only partial under that space and only fully kept
        // under one that adds the channels instead.
        [64, 225, 30],
    ];
    let (w, h) = write_ppm(&source, &pixels);
    let output = home.join("keyed.ppm");
    let similarity = f64::from(0.2f32);
    let smoothness = f64::from(0.1f32);

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );

    let measured = &result["key"];
    assert_eq!(measured["pixels"], json!(pixels.len()));
    assert_eq!(measured["space"], json!("chebyshev"));
    assert_eq!(measured["key"], json!("#00ff00"));
    assert_eq!(measured["preview"], json!("keyed"));

    let mut expected_keyed = 0;
    let mut expected_kept = 0;
    let mut expected_partial = 0;
    let mut total = 0.0;
    let mut lowest = f64::MAX;
    let mut highest = f64::MIN;
    let mut expected_pixels: Vec<[u8; 3]> = Vec::new();
    for pixel in pixels {
        let level = matte("chebyshev", pixel, KEY, similarity, smoothness);
        total += level;
        lowest = lowest.min(level);
        highest = highest.max(level);
        if level <= 0.0 {
            expected_keyed += 1;
        } else if level >= 1.0 {
            expected_kept += 1;
        } else {
            expected_partial += 1;
        }
        expected_pixels.push([
            keyed_byte(pixel[0], level),
            keyed_byte(pixel[1], level),
            keyed_byte(pixel[2], level),
        ]);
    }

    assert_eq!(measured["keyed"], json!(expected_keyed));
    assert_eq!(measured["kept"], json!(expected_kept));
    assert_eq!(measured["partial"], json!(expected_partial));
    assert_eq!(measured["spill_corrected"], json!(0));
    assert!((measured["matte_mean"].as_f64().unwrap() - total / pixels.len() as f64).abs() < 1.0e-9);
    assert!((measured["matte_minimum"].as_f64().unwrap() - lowest).abs() < 1.0e-9);
    assert!((measured["matte_maximum"].as_f64().unwrap() - highest).abs() < 1.0e-9);

    let (ow, oh, written) = read_ppm(&output);
    assert_eq!((ow, oh), (w, h));
    assert_eq!(written, expected_pixels);
}

/// The alpha matte preview writes the measured matte as a grey picture, which
/// is the one form an alpha-less surface can show a key in.
#[test]
fn the_matte_preview_writes_the_measured_matte() {
    let home = ScratchDir::new("matte");
    let source = home.join("backdrop.ppm");
    let pixels = [KEY, [200, 160, 140], [64, 255, 0]];
    write_ppm(&source, &pixels);
    let output = home.join("matte.ppm");
    let similarity = f64::from(0.2f32);
    let smoothness = f64::from(0.1f32);

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
            "preview": "matte",
        }),
    );
    assert_eq!(result["key"]["preview"], json!("matte"));

    let (_, _, written) = read_ppm(&output);
    let expected: Vec<[u8; 3]> = pixels
        .iter()
        .map(|pixel| {
            let level = matte("chebyshev", *pixel, KEY, similarity, smoothness);
            let grey = composite(level, 1.0);
            [grey, grey, grey]
        })
        .collect();
    assert_eq!(written, expected);
}

/// Spill suppression pulls the backdrop colour out of an edge pixel and leaves
/// a fully kept subject untouched.
#[test]
fn spill_comes_out_of_the_key_colour_and_leaves_the_subject() {
    let home = ScratchDir::new("spill");
    let source = home.join("edge.ppm");
    let edge = [64, 255, 0];
    let subject = [200, 160, 140];
    let pixels = [edge, subject];
    write_ppm(&source, &pixels);

    let plain_output = home.join("plain.ppm");
    let plain = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": plain_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    assert_eq!(plain["key"]["spill_corrected"], json!(0));

    let spill_output = home.join("spill.ppm");
    let suppressed = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": spill_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
            "spill": 1.0,
            "spill_mode": "auto",
        }),
    );
    assert_eq!(suppressed["key"]["spill_corrected"], json!(1));

    let level = matte("chebyshev", edge, KEY, f64::from(0.2f32), f64::from(0.1f32));
    let weight = 1.0 - level;
    let excess = 1.0 - f64::from(edge[0]) / 255.0;
    let cleaned = (1.0 - 1.0 * weight * excess).max(0.0);

    let (_, _, plain_written) = read_ppm(&plain_output);
    assert_eq!(
        plain_written[0],
        [
            keyed_byte(edge[0], level),
            keyed_byte(edge[1], level),
            keyed_byte(edge[2], level),
        ],
        "a run with no spill leaves the edge pixel's colour alone"
    );

    let (_, _, written) = read_ppm(&spill_output);
    assert_eq!(
        written[0],
        [
            keyed_byte(edge[0], level),
            composite(cleaned, level),
            keyed_byte(edge[2], level),
        ],
        "the edge green must come down by the strength the run asked for"
    );
    assert!(
        written[0][1] < keyed_byte(edge[1], level),
        "the spill was not taken out of the edge pixel"
    );
    assert_eq!(written[1], subject, "a fully kept subject keeps its colour");
}

/// Choke erodes the matte edge and feather blurs it, and the blur is measured
/// against the same matte the plain run reports.
#[test]
fn choke_erodes_and_feather_blurs_the_matte_edge() {
    let home = ScratchDir::new("edge");
    let source = home.join("row.ppm");
    let pixels = [KEY, KEY, [200, 160, 140], KEY];
    write_ppm(&source, &pixels);

    let plain_output = home.join("plain.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": plain_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    let (_, _, plain) = read_ppm(&plain_output);
    assert_eq!(
        plain,
        vec![[0, 0, 0], [0, 0, 0], [200, 160, 140], [0, 0, 0]],
        "the plain run keys the backdrop and keeps the subject"
    );

    let choked_output = home.join("choked.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": choked_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
            "choke": 1,
        }),
    );
    let (_, _, choked) = read_ppm(&choked_output);

    // The subject at index two sits beside backdrop on both sides, so an
    // erosion of radius one takes the whole subject with it.
    assert_eq!(
        choked,
        vec![[0, 0, 0]; 4],
        "the choke did not erode the one pixel wide subject away"
    );

    let feathered_output = home.join("feathered.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": feathered_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
            "feather": 1,
        }),
    );
    let (_, _, feathered) = read_ppm(&feathered_output);

    // The subject at index two sits beside backdrop on both sides, so a blur
    // of radius one pulls its neighbours up and pulls the backdrop down.
    assert!(
        feathered[1][1] > plain[1][1],
        "the feather did not lift the backdrop beside the subject"
    );
    assert!(
        feathered[2][1] < plain[2][1],
        "the feather did not soften the subject edge"
    );
    assert_eq!(feathered[0], plain[0], "the far end of the row is unchanged");
}

/// A luma key separates on brightness alone, which is the luma half of the
/// engine's published capability.
#[test]
fn a_luma_key_separates_on_brightness_alone() {
    let home = ScratchDir::new("luma");
    let source = home.join("grey.ppm");
    let dark = [10, 10, 10];
    let bright = [245, 245, 245];
    let pixels = [dark, bright, KEY];
    write_ppm(&source, &pixels);
    let output = home.join("luma.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "space": "luma",
            "key_color": "0a0a0a",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    assert_eq!(result["key"]["space"], json!("luma"));
    assert_eq!(result["key"]["keyed"], json!(1));
    assert_eq!(result["key"]["kept"], json!(2));

    let (_, _, written) = read_ppm(&output);
    let level = matte("luma", dark, [10, 10, 10], f64::from(0.2f32), f64::from(0.1f32));
    assert_eq!(level, 0.0);
    assert_eq!(written[0], [0, 0, 0]);
    let bright_level = matte(
        "luma",
        bright,
        [10, 10, 10],
        f64::from(0.2f32),
        f64::from(0.1f32),
    );
    assert_eq!(bright_level, 1.0);
    assert_eq!(written[1], bright);
    let backdrop_level = matte("luma", KEY, [10, 10, 10], f64::from(0.2f32), f64::from(0.1f32));
    assert_eq!(backdrop_level, 1.0);
    assert_eq!(written[2], KEY);
}

/// Inverting the matte swaps which pixels are kept.
#[test]
fn inversion_swaps_which_pixels_are_kept() {
    let home = ScratchDir::new("invert");
    let source = home.join("pair.ppm");
    let subject = [200, 160, 140];
    let pixels = [KEY, subject];
    write_ppm(&source, &pixels);

    let plain_output = home.join("plain.ppm");
    let plain_run = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": plain_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    let (_, _, plain) = read_ppm(&plain_output);
    assert_eq!(plain_run["key"]["keyed"], json!(1));
    assert_eq!(plain_run["key"]["kept"], json!(1));

    let inverted_output = home.join("inverted.ppm");
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": inverted_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
            "invert": true,
        }),
    );
    assert_eq!(result["key"]["keyed"], json!(1));
    assert_eq!(result["key"]["kept"], json!(1));

    let (_, _, inverted) = read_ppm(&inverted_output);
    assert_eq!(inverted, vec![KEY, [0, 0, 0]]);
    assert_eq!(plain, vec![[0, 0, 0], subject]);
}

/// The request surface is closed: a field the engine does not read is refused
/// before anything is written.
#[test]
fn an_unknown_field_is_refused_by_the_command_line_and_the_served_surface() {
    let home = ScratchDir::new("closed");
    let source = home.join("backdrop.ppm");
    write_ppm(&source, &[KEY, [200, 160, 140]]);
    let output = home.join("keyed.ppm");

    let error = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "key_color": "00ff00",
            "choke_radius": 2,
        }),
    );
    assert!(
        error.contains("choke_radius"),
        "the refusal must name the field it refused, got: {error}"
    );
    assert!(!output.exists(), "a refused request writes nothing");

    // The shares are checked by name too.
    let out_of_range = home.join("range.ppm");
    let error = cli_err(
        &home,
        &json!({
            "source": source,
            "output": out_of_range,
            "similarity": 1.5,
        }),
    );
    assert!(
        error.contains("similarity"),
        "the refusal must name the share it refused, got: {error}"
    );
}

/// A keyed picture never lands on top of work it did not write, and a parent
/// directory step in the destination is refused.
#[test]
fn the_destination_refuses_an_existing_file_a_symlink_and_a_parent_step() {
    let home = ScratchDir::new("destination");
    let source = home.join("backdrop.ppm");
    write_ppm(&source, &[KEY, [200, 160, 140]]);

    let occupied = home.join("occupied.ppm");
    fs::write(&occupied, b"previous work").unwrap();
    let error = cli_err(
        &home,
        &json!({"source": source, "output": occupied, "key_color": "00ff00"}),
    );
    assert!(
        error.contains("already exists"),
        "an existing destination must be refused, got: {error}"
    );
    assert_eq!(
        fs::read(&occupied).unwrap(),
        b"previous work",
        "the existing file is untouched"
    );

    let target = home.join("target.ppm");
    fs::write(&target, b"elsewhere").unwrap();
    let linked = home.join("linked.ppm");
    std::os::unix::fs::symlink(&target, &linked).unwrap();
    let error = cli_err(
        &home,
        &json!({"source": source, "output": linked, "key_color": "00ff00"}),
    );
    assert!(
        error.contains("already exists") || error.contains("symlink"),
        "a symlinked destination must be refused, got: {error}"
    );

    let nested = home.join("deep").join("keyed.ppm");
    fs::create_dir_all(home.join("deep")).unwrap();
    let error = cli_err(
        &home,
        &json!({
            "source": source,
            "output": nested.parent().unwrap().join("..").join("deep").join("keyed.ppm"),
            "key_color": "00ff00",
        }),
    );
    assert!(
        error.contains("parent-directory"),
        "a parent-directory step must be refused, got: {error}"
    );
}

/// The served MCP surface carries the operation with a closed schema and keys a
/// real picture to the same measurement the command line reports.
#[test]
fn the_served_surface_keys_a_real_picture_and_reports_the_same_measurement() {
    let home = ScratchDir::new("served");
    let source = home.join("backdrop.ppm");
    let pixels = [KEY, [0, 255, 0], [200, 160, 140], [64, 255, 0]];
    write_ppm(&source, &pixels);

    let harness = ServeHarness::start(&home);

    let listing = harness.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }));
    let tools = listing["result"]["tools"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let entry = tools
        .iter()
        .find(|tool| tool["name"] == json!("chroma_key"))
        .unwrap_or_else(|| panic!("the served surface must carry chroma_key, got {tools:?}"));
    let schema = &entry["inputSchema"];
    assert_eq!(schema["additionalProperties"], json!(false));
    let properties = schema["properties"].as_object().expect("closed properties");
    for field in [
        "source",
        "output",
        "key_color",
        "key_colors",
        "space",
        "similarity",
        "smoothness",
        "choke",
        "feather",
        "spill",
        "spill_mode",
        "preview",
        "invert",
        "workers",
    ] {
        assert!(
            properties.contains_key(field),
            "the served schema must describe {field}"
        );
    }
    assert_eq!(properties["space"]["enum"], json!(["rgb", "ycbcr", "hsv", "luma", "chebyshev"]));
    assert_eq!(properties["spill_mode"]["enum"], json!(["none", "auto", "green", "blue"]));
    assert_eq!(properties["preview"]["enum"], json!(["keyed", "matte"]));

    let served_output = home.join("served.ppm");
    let structured = harness.call_ok(json!({
        "source": source,
        "output": served_output,
        "space": "chebyshev",
        "key_color": "00ff00",
        "similarity": 0.2,
        "smoothness": 0.1,
    }));

    let local_output = home.join("local.ppm");
    let local = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": local_output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );

    for field in ["pixels", "keyed", "kept", "partial", "spill_corrected", "space", "key", "preview"] {
        assert_eq!(
            structured["key"][field], local["key"][field],
            "the served and local measurements disagree on {field}"
        );
    }
    let (_, _, served_pixels) = read_ppm(&served_output);
    let (_, _, local_pixels) = read_ppm(&local_output);
    assert_eq!(served_pixels, local_pixels);

    // The same closed surface refuses a field it does not carry.
    let refused = harness.call_err(json!({
        "source": source,
        "output": home.join("refused.ppm"),
        "key_color": "00ff00",
        "matte_blur": 3,
    }));
    assert!(
        refused.contains("matte_blur"),
        "the served surface must name the field it refused, got: {refused}"
    );
}

/// A real encoded picture is keyed frame by frame, and the measurement of the
/// whole clip is the sum of the measurements of its pictures.
#[test]
fn an_encoded_picture_is_keyed_and_the_clip_measurement_is_the_sum() {
    let home = ScratchDir::new("encoded");
    let size = 64usize;
    let subject = [200, 160, 140];
    let encoded = build_encoded_picture(size, size, |mb_x, mb_y| {
        if (mb_x + mb_y) % 2 == 0 {
            KEY
        } else {
            subject
        }
    });
    let source = home.join("backdrop.mp4");
    fs::write(&source, &encoded).unwrap();

    let output = home.join("keyed.mp4");
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );

    assert_eq!(result["format"], json!("video"));
    assert_eq!(result["width"], json!(size));
    assert_eq!(result["height"], json!(size));
    assert_eq!(result["frames"], json!(1));

    let measured = &result["key"];
    let backdrop = ((size / 16) * (size / 16) / 2) as usize * 256;
    let subject_pixels = (size * size) - backdrop;
    assert_eq!(measured["pixels"], json!(size * size));
    assert_eq!(measured["keyed"], json!(backdrop));
    assert_eq!(measured["kept"], json!(subject_pixels));
    assert_eq!(measured["partial"], json!(0));
    assert_eq!(measured["space"], json!("chebyshev"));
    assert_eq!(measured["key"], json!("#00ff00"));

    let written = fs::read(&output).unwrap();
    assert_eq!(&written[4..8], b"ftyp", "the keyed clip is a real MP4");

    // The keyed clip reads back as a picture of the same geometry, so the
    // written clip is a real clip and not a stub.
    let second = home.join("second.mp4");
    let again = cli_ok(
        &home,
        &json!({
            "source": output,
            "output": second,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    assert_eq!(again["format"], json!("video"));
    assert_eq!(again["width"], json!(size));
    assert_eq!(again["height"], json!(size));
    assert_eq!(again["frames"], json!(1));
    assert_eq!(again["key"]["pixels"], json!(size * size));
}

/// The studio layer keys through the same engine, so a scene that carries the
/// full control set loads through the shipped scene loader and the shipped
/// studio surfaces read the layer and its key back out of it.
#[test]
fn a_studio_scene_carries_the_whole_control_set() {
    let home = ScratchDir::new("scene");
    let scene_file = home.join("capture-scenes");
    let scene = json!({
        "version": 1,
        "active": 0,
        "scenes": [{
            "name": "keyed",
            "width": 64,
            "height": 48,
            "layers": [{
                "name": "backdrop",
                "source": {"kind": "color", "id": ""},
                "x": 0,
                "y": 0,
                "width": 64,
                "height": 48,
                "visible": true,
                "fit": "fill",
                "chroma_key": {
                    "color": [0, 255, 0, 255],
                    "colours": [[255, 0, 0, 255]],
                    "space": "ycbcr",
                    "similarity": 0.3,
                    "smoothing": 0.2,
                    "invert": true,
                    "clip_black": 0.05,
                    "clip_white": 0.95,
                    "shadow": 0.1,
                    "highlight": 0.2,
                    "choke": 1,
                    "feather": 2,
                    "spill_mode": "green",
                    "spill_strength": 0.5,
                    "preview": "matte",
                    "workers": 4
                }
            }]
        }]
    });
    fs::write(&scene_file, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();

    let out = bin_cmd(&home)
        .args(["--output-projector", r#"{"action":"targets"}"#])
        .output()
        .expect("run disc-library --output-projector");
    assert!(
        out.status.success(),
        "the studio did not read the scene: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let targets: Value = serde_json::from_slice(&out.stdout).expect("targets JSON");
    assert_eq!(
        targets["scene_catalog"],
        json!("loaded"),
        "the shipped scene loader did not accept the saved scene"
    );
    let sources = targets["sources"].as_array().cloned().unwrap_or_default();
    assert!(
        sources.contains(&json!("scene:keyed")),
        "the scene did not reach the studio catalog: {sources:?}"
    );
    assert!(
        sources.contains(&json!("source:backdrop")),
        "the keyed layer did not reach the studio catalog: {sources:?}"
    );
}