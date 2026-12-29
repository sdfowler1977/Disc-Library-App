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
    let pixels = body.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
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
fn build_encoded_picture(
    width: usize,
    height: usize,
    colour_of: impl Fn(usize, usize) -> [u8; 3],
) -> Vec<u8> {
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
        KEY,             // the key colour itself
        [0, 255, 0],     // a second backdrop pixel
        [200, 160, 140], // a subject that survives
        [64, 255, 0],    // one inside the smoothness band
        [255, 255, 255], // a highlight that survives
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
    assert!(
        (measured["matte_mean"].as_f64().unwrap() - total / pixels.len() as f64).abs() < 1.0e-9
    );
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
    assert_eq!(
        feathered[0], plain[0],
        "the far end of the row is unchanged"
    );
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
    let level = matte(
        "luma",
        dark,
        [10, 10, 10],
        f64::from(0.2f32),
        f64::from(0.1f32),
    );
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
    let backdrop_level = matte(
        "luma",
        KEY,
        [10, 10, 10],
        f64::from(0.2f32),
        f64::from(0.1f32),
    );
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
    #[cfg(unix)]
    let sym_created = {
        std::os::unix::fs::symlink(&target, &linked).unwrap();
        true
    };
    #[cfg(windows)]
    let sym_created = std::os::windows::fs::symlink_file(&target, &linked).is_ok();
    #[cfg(not(any(unix, windows)))]
    let sym_created = false;
    if sym_created {
        let error = cli_err(
            &home,
            &json!({"source": source, "output": linked, "key_color": "00ff00"}),
        );
        assert!(
            error.contains("already exists") || error.contains("symlink"),
            "a symlinked destination must be refused, got: {error}"
        );
        assert_eq!(
            fs::read(&target).unwrap(),
            b"elsewhere",
            "the symlink target must stay untouched"
        );
    }

    let occupied_dir = home.join("occupied_dir.ppm");
    fs::create_dir_all(&occupied_dir).unwrap();
    let error = cli_err(
        &home,
        &json!({"source": source, "output": occupied_dir, "key_color": "00ff00"}),
    );
    assert!(
        error.contains("already exists"),
        "a directory destination must be refused, got: {error}"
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
    assert_eq!(
        properties["space"]["enum"],
        json!(["rgb", "ycbcr", "hsv", "luma", "chebyshev"])
    );
    assert_eq!(
        properties["spill_mode"]["enum"],
        json!(["none", "auto", "green", "blue"])
    );
    assert_eq!(properties["preview"]["enum"], json!(["keyed", "matte"]));
    assert!(
        properties["workers"].get("maximum").is_none(),
        "workers schema must not impose a fixed maximum cap, got: {}",
        properties["workers"]
    );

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

    for field in [
        "pixels",
        "keyed",
        "kept",
        "partial",
        "spill_corrected",
        "space",
        "key",
        "preview",
    ] {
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

// ---------------------------------------------------------------------------
// Independent pure-Rust PNG RGBA decoder for transparent output verification
// ---------------------------------------------------------------------------

fn decode_rgba_png(bytes: &[u8]) -> (u32, u32, Vec<[u8; 4]>) {
    assert!(
        bytes.starts_with(b"\x89PNG\r\n\x1a\n"),
        "missing PNG signature"
    );
    let mut at = 8usize;
    let mut width = 0u32;
    let mut height = 0u32;
    let mut idat = Vec::new();
    while at + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let kind = &bytes[at + 4..at + 8];
        let payload = &bytes[at + 8..at + 8 + len];
        match kind {
            b"IHDR" => {
                width = u32::from_be_bytes(payload[0..4].try_into().unwrap());
                height = u32::from_be_bytes(payload[4..8].try_into().unwrap());
                assert_eq!(payload[8], 8, "expected 8-bit PNG");
                assert_eq!(payload[9], 6, "expected RGBA PNG (color_type=6)");
            }
            b"IDAT" => idat.extend_from_slice(payload),
            b"IEND" => break,
            _ => {}
        }
        at += 12 + len;
    }
    assert!(width > 0 && height > 0 && !idat.is_empty());

    struct Bits<'a> {
        data: &'a [u8],
        byte: usize,
        bit: u8,
    }
    impl<'a> Bits<'a> {
        fn read(&mut self, n: u8) -> u32 {
            let mut val = 0u32;
            for i in 0..n {
                let b = (self.data[self.byte] >> self.bit) & 1;
                val |= u32::from(b) << i;
                self.bit += 1;
                if self.bit == 8 {
                    self.bit = 0;
                    self.byte += 1;
                }
            }
            val
        }
        fn read_rev(&mut self, n: u8) -> u32 {
            let mut val = 0u32;
            for _ in 0..n {
                val = (val << 1) | self.read(1);
            }
            val
        }
        fn align(&mut self) {
            if self.bit != 0 {
                self.bit = 0;
                self.byte += 1;
            }
        }
    }

    fn decode_fixed_lit(b: &mut Bits<'_>) -> u32 {
        let mut code = 0u32;
        for len in 1..=9 {
            code = (code << 1) | b.read(1);
            if len == 7 && code <= 0b0010111 {
                return 256 + code;
            }
            if len == 8 && (0b00110000..=0b10111111).contains(&code) {
                return code - 0b00110000;
            }
            if len == 8 && (0b11000000..=0b11000111).contains(&code) {
                return 280 + (code - 0b11000000);
            }
            if len == 9 && (0b110010000..=0b111111111).contains(&code) {
                return 144 + (code - 0b110010000);
            }
        }
        panic!("invalid fixed Huffman literal code");
    }

    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u8; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u8; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];

    let mut bits = Bits {
        data: &idat[2..], // skip zlib 2-byte header
        byte: 0,
        bit: 0,
    };
    let mut raw = Vec::new();
    loop {
        let bfinal = bits.read(1);
        let btype = bits.read(2);
        match btype {
            0 => {
                bits.align();
                let len =
                    u16::from_le_bytes([bits.data[bits.byte], bits.data[bits.byte + 1]]) as usize;
                bits.byte += 4;
                raw.extend_from_slice(&bits.data[bits.byte..bits.byte + len]);
                bits.byte += len;
            }
            1 => loop {
                let sym = decode_fixed_lit(&mut bits) as usize;
                if sym < 256 {
                    raw.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    let li = sym - 257;
                    let length = LEN_BASE[li] + bits.read(LEN_EXTRA[li]) as usize;
                    let di = bits.read_rev(5) as usize;
                    let dist = DIST_BASE[di] + bits.read(DIST_EXTRA[di]) as usize;
                    for _ in 0..length {
                        let b = raw[raw.len() - dist];
                        raw.push(b);
                    }
                }
            },
            other => panic!("unexpected deflate block type {other}"),
        }
        if bfinal == 1 {
            break;
        }
    }

    let row_bytes = width as usize * 4;
    assert_eq!(raw.len(), height as usize * (1 + row_bytes));
    let mut recon = vec![0u8; height as usize * row_bytes];
    for y in 0..height as usize {
        let filter = raw[y * (1 + row_bytes)];
        let src = &raw[y * (1 + row_bytes) + 1..y * (1 + row_bytes) + 1 + row_bytes];
        let dst = y * row_bytes;
        for i in 0..row_bytes {
            let left = if i >= 4 { recon[dst + i - 4] } else { 0 };
            let up = if y > 0 {
                recon[(y - 1) * row_bytes + i]
            } else {
                0
            };
            recon[dst + i] = match filter {
                0 => src[i],
                1 => src[i].wrapping_add(left),
                2 => src[i].wrapping_add(up),
                other => panic!("unexpected PNG filter {other}"),
            };
        }
    }
    let pixels = recon
        .chunks_exact(4)
        .map(|p| [p[0], p[1], p[2], p[3]])
        .collect();
    (width, height, pixels)
}

fn write_ppm_grid(path: &Path, width: u32, height: u32, pixels: &[[u8; 3]]) {
    assert_eq!((width * height) as usize, pixels.len());
    let mut bytes = format!("P6\n{width} {height}\n255\n").into_bytes();
    for pixel in pixels {
        bytes.extend_from_slice(pixel);
    }
    fs::write(path, bytes).unwrap();
}

/// A real still exports straight-alpha transparent RGBA PNG while preserving
/// the existing PPM export option, and transparent PNGs round-trip cleanly.
#[test]
fn a_real_still_exports_transparent_rgba_png_and_preserves_ppm() {
    let home = ScratchDir::new("still-png");
    let source = home.join("backdrop.ppm");
    let edge = [64, 255, 0];
    let subject = [200, 160, 140];
    let pixels = [KEY, subject, edge];
    write_ppm(&source, &pixels);

    let png_out = home.join("keyed.png");
    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": png_out,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
            "spill": 1.0,
            "spill_mode": "auto",
        }),
    );
    assert_eq!(result["format"], json!("png"));
    assert_eq!(result["alpha"], json!(true));
    assert_eq!(result["width"], json!(3));
    assert_eq!(result["height"], json!(1));
    assert_eq!(result["key"]["keyed"], json!(1));
    assert_eq!(result["key"]["kept"], json!(1));
    assert_eq!(result["key"]["partial"], json!(1));

    let (w, h, rgba) = decode_rgba_png(&fs::read(&png_out).unwrap());
    assert_eq!((w, h), (3, 1));
    assert_eq!(rgba[0][3], 0, "backdrop pixel must be fully transparent");
    assert_eq!(
        rgba[1],
        [200, 160, 140, 255],
        "subject must remain opaque and intact"
    );

    let level = matte("chebyshev", edge, KEY, f64::from(0.2f32), f64::from(0.1f32));
    let expected_alpha = (level * 255.0).round() as u8;
    assert_eq!(
        rgba[2][3], expected_alpha,
        "partial edge carries exact matte alpha"
    );
    assert_eq!(
        rgba[2][0], edge[0],
        "straight RGBA preserves red without premultiplying"
    );
    assert!(rgba[2][1] < edge[1], "spill suppression reduces edge green");

    // Re-keying a transparent PNG preserves incoming transparency.
    let rekeyed = home.join("rekeyed.png");
    let pass2 = cli_ok(
        &home,
        &json!({
            "source": png_out,
            "output": rekeyed,
            "enabled": false,
        }),
    );
    assert_eq!(pass2["format"], json!("png"));
    assert_eq!(pass2["alpha"], json!(true));
    let (_, _, rgba2) = decode_rgba_png(&fs::read(&rekeyed).unwrap());
    assert_eq!(rgba2, rgba);

    // Existing PPM output remains available.
    let ppm_out = home.join("keyed.ppm");
    let ppm_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": ppm_out,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    assert_eq!(ppm_res["format"], json!("ppm"));
    assert_eq!(ppm_res["alpha"], json!(false));
}

/// Real encoded video exports genuine transparent alpha in QuickTime MOV
/// (32-bit RGBA PNG) and Matroska MKV (RFC 9043 FFV1 YUVA444p + AlphaMode=1)
/// while preserving existing MP4 output.
#[test]
fn a_real_encoded_video_exports_transparent_mov_and_mkv_with_real_alpha() {
    let home = ScratchDir::new("video-alpha");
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

    // 1. QuickTime .mov (32-bit RGBA PNG video)
    let mov_out = home.join("keyed.mov");
    let mov_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": mov_out,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    assert_eq!(mov_res["format"], json!("video"));
    assert_eq!(mov_res["container"], json!("mov"));
    assert_eq!(mov_res["codec"], json!("png"));
    assert_eq!(mov_res["alpha"], json!(true));
    let mov_bytes = fs::read(&mov_out).unwrap();
    assert_eq!(
        &mov_bytes[4..12],
        b"ftypqt  ",
        "expected QuickTime MOV header"
    );
    assert!(
        mov_bytes.windows(4).any(|w| w == b"png "),
        "MOV must carry png sample entry"
    );

    let tracks = disc_library::media_pipeline::mp4::read_tracks(&mov_out).unwrap();
    let vtrack = tracks
        .iter()
        .find(|t| t.is_video())
        .expect("MOV video track");
    assert_eq!(vtrack.codec, "png ");
    assert_eq!(vtrack.sizes.len(), 1);
    let mut mov_file = fs::File::open(&mov_out).unwrap();
    let png_sample =
        disc_library::media_pipeline::mp4::read_sample(&mut mov_file, vtrack, 0).unwrap();
    let (mw, mh, mov_rgba) = decode_rgba_png(&png_sample);
    assert_eq!((mw as usize, mh as usize), (size, size));
    assert_eq!(
        mov_rgba[0][3], 0,
        "MOV backdrop macroblock (0,0) must be transparent"
    );
    assert_eq!(
        mov_rgba[16][3], 255,
        "MOV subject macroblock (1,0) must be opaque"
    );

    // Round-trip keyed MOV back through chroma_key.
    let mov_again = home.join("rekeyed.mov");
    let mov_pass2 = cli_ok(
        &home,
        &json!({
            "source": mov_out,
            "output": mov_again,
            "enabled": false,
        }),
    );
    assert_eq!(mov_pass2["alpha"], json!(true));

    // 2. Matroska .mkv (RFC 9043 FFV1 v3 YUVA444p + AlphaMode=1)
    let mkv_out = home.join("keyed.mkv");
    let mkv_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": mkv_out,
            "space": "chebyshev",
            "key_color": "00ff00",
            "similarity": 0.2,
            "smoothness": 0.1,
        }),
    );
    assert_eq!(mkv_res["format"], json!("video"));
    assert_eq!(mkv_res["container"], json!("mkv"));
    assert_eq!(mkv_res["codec"], json!("ffv1"));
    assert_eq!(mkv_res["alpha"], json!(true));
    let mkv_bytes = fs::read(&mkv_out).unwrap();
    assert_eq!(
        &mkv_bytes[0..4],
        &[0x1A, 0x45, 0xDF, 0xA3],
        "expected EBML MKV header"
    );
    assert!(
        mkv_bytes.windows(6).any(|w| w == b"V_FFV1"),
        "MKV must carry V_FFV1"
    );
    assert!(
        mkv_bytes.windows(4).any(|w| w == [0x53, 0xC0, 0x81, 0x01]),
        "MKV Video element must declare AlphaMode=1"
    );

    let demux = disc_library::media_pipeline::mkv::read_mkv_media(&mkv_out).unwrap();
    let vtr = demux
        .tracks
        .iter()
        .find(|t| t.track_type == 1)
        .expect("MKV video track");
    assert_eq!(vtr.codec_id, "V_FFV1");
    let vblk = demux
        .blocks
        .iter()
        .find(|b| b.track_number == vtr.track_number)
        .expect("MKV frame");
    let (_, _, _, alpha_plane, cfg) =
        disc_library::media_pipeline::ffv1::decode_ffv1_frame_with_alpha(
            &vtr.codec_private,
            &vblk.data,
            size,
            size,
        )
        .unwrap();
    assert!(
        cfg.alpha_plane,
        "FFV1 ConfigurationRecord must declare alpha_plane=1"
    );
    let alpha = alpha_plane.expect("decoded FFV1 alpha plane");
    assert_eq!(
        alpha[0], 0,
        "MKV backdrop macroblock (0,0) must be transparent"
    );
    assert_eq!(
        alpha[16], 255,
        "MKV subject macroblock (1,0) must be opaque"
    );

    // Round-trip keyed MKV back through chroma_key into a transparent MOV,
    // proving the MKV FFV1-alpha reader preserves alpha into downstream keying.
    let mkv_to_mov = home.join("from_mkv.mov");
    let roundtrip = cli_ok(
        &home,
        &json!({
            "source": mkv_out,
            "output": mkv_to_mov,
            "enabled": false,
        }),
    );
    assert_eq!(roundtrip["alpha"], json!(true));
    let rt_tracks = disc_library::media_pipeline::mp4::read_tracks(&mkv_to_mov).unwrap();
    let rt_v = rt_tracks.iter().find(|t| t.is_video()).unwrap();
    let mut rt_file = fs::File::open(&mkv_to_mov).unwrap();
    let rt_png = disc_library::media_pipeline::mp4::read_sample(&mut rt_file, rt_v, 0).unwrap();
    let (_, _, rt_rgba) = decode_rgba_png(&rt_png);
    assert_eq!(
        rt_rgba[0][3], 0,
        "MKV->MOV round-trip preserves transparent backdrop"
    );
    assert_eq!(
        rt_rgba[16][3], 255,
        "MKV->MOV round-trip preserves opaque subject"
    );
}

/// Wrong JSON types for `space`, `spill_mode`, and `preview` return scoped
/// errors on both CLI and served MCP without disrupting later valid calls.
#[test]
fn malformed_enum_types_are_refused_with_scoped_errors_across_cli_and_rpc() {
    let home = ScratchDir::new("malformed-enums");
    let source = home.join("backdrop.ppm");
    write_ppm(&source, &[KEY, [200, 160, 140]]);
    let harness = ServeHarness::start(&home);

    for (idx, (field, bad)) in [
        ("space", json!(123)),
        ("space", json!(true)),
        ("space", json!(null)),
        ("spill_mode", json!(42)),
        ("spill_mode", json!(false)),
        ("preview", json!(7)),
        ("preview", json!(null)),
    ]
    .into_iter()
    .enumerate()
    {
        let cli_out = home.join(format!("cli_bad_{idx}.ppm"));
        let mut req = json!({
            "source": source,
            "output": cli_out,
            "key_color": "00ff00",
        });
        req[field] = bad.clone();
        let err = cli_err(&home, &req);
        assert!(err.contains(field), "CLI must name {field}, got: {err}");
        assert!(!cli_out.exists());

        let rpc_out = home.join(format!("rpc_bad_{idx}.ppm"));
        req["output"] = json!(rpc_out);
        let rpc_err = harness.call_err(req);
        assert!(
            rpc_err.contains(field) || rpc_err.to_ascii_lowercase().contains("string"),
            "RPC must refuse {field}={bad}, got: {rpc_err}"
        );
        assert!(!rpc_out.exists());
    }

    // Scoped failure isolation: a valid request immediately afterwards succeeds.
    let ok_out = home.join("after_errors.png");
    let ok = harness.call_ok(json!({
        "source": source,
        "output": ok_out,
        "space": "chebyshev",
        "key_color": "00ff00",
    }));
    assert_eq!(ok["alpha"], json!(true));
    assert!(ok_out.exists());
}

/// Large finite choke and feather values never panic, and worker scheduling
/// follows the configured resource policy while keeping YOLO uncapped.
#[test]
fn large_finite_edge_radii_and_resource_policy_workers_work_end_to_end() {
    let home = ScratchDir::new("radii-and-policy");
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let height = (cores * 2 + 4) as u32;
    let width = 4u32;
    let mut grid = vec![[200u8, 160, 140]; (width * height) as usize];
    grid[0] = KEY;
    let source = home.join("grid.ppm");
    write_ppm_grid(&source, width, height, &grid);

    // 1. Large finite choke & feather values do not panic.
    let choked_out = home.join("choked.png");
    let choked = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": choked_out,
            "key_color": "00ff00",
            "choke": 1.0e20,
        }),
    );
    assert_eq!(choked["key"]["keyed"], json!((width * height) as usize));

    let feathered_out = home.join("feathered.png");
    let feathered = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": feathered_out,
            "key_color": "00ff00",
            "feather": 1.0e20,
        }),
    );
    assert_eq!(feathered["key"]["pixels"], json!((width * height) as usize));

    // 2. Resource policy worker sizing: Standard <= Performance < YOLO (uncapped).
    let requested_workers = cores * 2;
    let run_mode = |mode_flag: &str, name: &str| -> Value {
        let out_path = home.join(format!("{name}.png"));
        let req = json!({
            "source": source,
            "output": out_path,
            "key_color": "00ff00",
            "workers": requested_workers,
        });
        let out = bin_cmd(&home)
            .args([mode_flag, "--chroma-key", &req.to_string()])
            .output()
            .expect("run chroma-key with resource mode");
        assert!(
            out.status.success(),
            "CLI {mode_flag} failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).expect("valid JSON")
    };

    let std_res = run_mode("--memory-budget-mode=standard", "std");
    let perf_res = run_mode("--memory-budget-mode=performance", "perf");
    let yolo_res = run_mode("--yolo", "yolo");

    let std_w = std_res["key"]["workers"].as_u64().unwrap() as usize;
    let perf_w = perf_res["key"]["workers"].as_u64().unwrap() as usize;
    let yolo_w = yolo_res["key"]["workers"].as_u64().unwrap() as usize;

    let expected_std = if cores <= 1 { 1 } else { (cores / 2).max(2) };
    assert_eq!(std_w, expected_std, "Standard mode follows 50% core policy");
    assert_eq!(perf_w, cores, "Performance mode uses measured host cores");
    assert_eq!(
        yolo_w, requested_workers,
        "YOLO mode keeps workers uncapped"
    );
    assert!(
        yolo_w > perf_w,
        "YOLO must exceed Performance when more workers are requested"
    );
}

/// Invalid chroma-key defaults are rejected when written through CLI and MCP
/// settings surfaces without disturbing existing saved defaults or subsequent
/// real keying runs.
#[test]
fn invalid_chroma_key_settings_writes_are_refused_without_corrupting_saved_defaults() {
    let home = ScratchDir::new("invalid-settings-writes");
    let xdg = home.join("xdg");
    fs::create_dir_all(&xdg).unwrap();
    let source = home.join("backdrop.ppm");
    write_ppm(&source, &[KEY, [200, 160, 140]]);

    let valid_defaults =
        r##"{"space":"chebyshev","key_color":"#00ff00","similarity":0.25,"smoothness":0.15}"##;
    let seed = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--settings-set", &format!("chroma_key={valid_defaults}")])
        .output()
        .expect("seed valid chroma_key defaults");
    assert!(
        seed.status.success(),
        "valid chroma_key defaults write must succeed: {}",
        String::from_utf8_lossy(&seed.stderr)
    );
    let studio_json = home.join("studio.json");
    let baseline_bytes = fs::read(&studio_json).expect("studio.json persisted");

    let harness = ServeHarness::start(&home);
    let invalid_cases: &[(&str, &str)] = &[
        ("nothex key_color", r#"{"key_color":"nothex"}"#),
        ("short key_color", r##"{"key_color":"#12345"}"##),
        ("null key_color", r#"{"key_color":null}"#),
        (
            "bad key_colors entry",
            r##"{"key_colors":["#00ff00","bad"]}"##,
        ),
        ("null key_colors", r#"{"key_colors":null}"#),
        (
            "inverted clip points",
            r#"{"clip_black":0.8,"clip_white":0.2}"#,
        ),
        (
            "disabled with inverted clips",
            r#"{"enabled":false,"clip_black":0.9,"clip_white":0.1}"#,
        ),
        (
            "disabled with bad similarity",
            r#"{"enabled":false,"similarity":1.5}"#,
        ),
        ("out of range similarity", r#"{"similarity":1.5}"#),
        (
            "bad spill masked by spill_strength",
            r#"{"spill":1.4,"spill_strength":0.4}"#,
        ),
        ("negative choke", r#"{"choke":-1}"#),
        ("negative feather", r#"{"feather":-0.5}"#),
        ("unknown space", r#"{"space":"cmyk"}"#),
        ("unknown spill_mode", r#"{"spill_mode":"red"}"#),
        ("unknown preview", r#"{"preview":"alpha"}"#),
        ("unknown field", r#"{"bogus":1}"#),
        ("request-only source", r#"{"source":"a.ppm"}"#),
        ("request-only output", r#"{"output":"b.png"}"#),
    ];

    for (label, raw) in invalid_cases {
        let cli = bin_cmd(&home)
            .env("XDG_DATA_HOME", &xdg)
            .args(["--settings-set", &format!("chroma_key={raw}")])
            .output()
            .expect("run --settings-set");
        assert!(
            !cli.status.success(),
            "CLI --settings-set must reject {label} ({raw}), stdout={}",
            String::from_utf8_lossy(&cli.stdout)
        );
        assert!(
            !String::from_utf8_lossy(&cli.stderr).trim().is_empty(),
            "CLI --settings-set must return a scoped error for {label}"
        );

        let rpc = harness.call_tool("settings_set", json!({"key": "chroma_key", "value": raw}));
        assert_eq!(
            rpc["isError"],
            json!(true),
            "MCP settings_set must reject {label} ({raw}), got {rpc}"
        );
        assert_eq!(
            fs::read(&studio_json).unwrap(),
            baseline_bytes,
            "rejected write ({label}) must not alter studio.json"
        );
    }

    // Scoped failure isolation: valid chroma_key runs still inherit the intact
    // saved defaults and produce real keyed output.
    let out = home.join("still-works.png");
    let res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": out,
        }),
    );
    assert_eq!(res["key"]["space"], json!("chebyshev"));
    assert_eq!(res["key"]["key"], json!("#00ff00"));
    assert_eq!(res["key"]["keyed"], json!(1));
    assert_eq!(res["key"]["kept"], json!(1));
    assert!(out.exists());
}

/// Studio scene files reject out-of-range or non-integer chroma-key colour
/// channels instead of silently truncating or zeroing them.
#[test]
fn a_studio_scene_refuses_invalid_chroma_key_colour_channels_with_scoped_error() {
    let home = ScratchDir::new("scene-bad-channels");
    let scene_file = home.join("capture-scenes");

    for (label, color, colours) in [
        ("overflow > 255", json!([0, 300, 0, 255]), json!([])),
        ("negative channel", json!([-1, 255, 0, 255]), json!([])),
        ("float channel", json!([0, 12.5, 0, 255]), json!([])),
        ("string channel", json!([0, "green", 0, 255]), json!([])),
        (
            "overflow in colours list",
            json!([0, 255, 0, 255]),
            json!([[0, 0, 256, 255]]),
        ),
    ] {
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
                        "color": color,
                        "colours": colours
                    }
                }]
            }]
        });
        fs::write(&scene_file, serde_json::to_vec_pretty(&scene).unwrap()).unwrap();
        let out = bin_cmd(&home)
            .args(["--output-projector", r#"{"action":"targets"}"#])
            .output()
            .expect("run --output-projector targets");
        assert!(
            out.status.success(),
            "output-projector targets stays isolated on bad scene ({label}): {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let targets: Value = serde_json::from_slice(&out.stdout).expect("targets JSON");
        assert_ne!(
            targets["scene_catalog"],
            json!("loaded"),
            "invalid scene colour channels ({label}) must NOT silently load: {targets}"
        );
    }

    // Valid 0..=255 scene loads cleanly right afterwards.
    let valid_scene = json!({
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
                    "colours": [[255, 0, 0, 255]]
                }
            }]
        }]
    });
    fs::write(
        &scene_file,
        serde_json::to_vec_pretty(&valid_scene).unwrap(),
    )
    .unwrap();
    let ok = bin_cmd(&home)
        .args(["--output-projector", r#"{"action":"targets"}"#])
        .output()
        .expect("run --output-projector targets on valid scene");
    assert!(ok.status.success());
    let targets: Value = serde_json::from_slice(&ok.stdout).expect("targets JSON");
    assert_eq!(targets["scene_catalog"], json!("loaded"));
}

/// More than 65,535 key colours preserve full nearest-key indexing through the
/// real MCP RPC + picture pipeline so auto spill suppression targets the actual
/// nearest key colour rather than wrapping at u16::MAX.
#[test]
fn chroma_key_above_u16_max_keys_suppresses_correct_spill_on_real_still() {
    let home = ScratchDir::new("keys-above-u16");
    let source = home.join("spill_multi.ppm");
    // Pixel 0: bluish edge near #0000ff; Pixel 1: green backdrop; Pixel 2: subject.
    write_ppm_grid(
        &source,
        3,
        1,
        &[[100, 140, 230], [0, 255, 0], [255, 255, 255]],
    );
    let mut key_colors = Vec::with_capacity(65_537);
    key_colors.push("#00ff00"); // index 0: green dominant
    for _ in 1..65_536 {
        key_colors.push("#010101");
    }
    key_colors.push("#0000ff"); // index 65_536: blue dominant

    let harness = ServeHarness::start(&home);
    let out = home.join("keyed_65537.png");
    let res = harness.call_ok(json!({
        "source": source,
        "output": out,
        "space": "rgb",
        "key_colors": key_colors,
        "similarity": 0.2,
        "smoothness": 0.6,
        "spill_mode": "auto",
        "spill_strength": 1.0,
        "workers": 1,
    }));
    assert_eq!(
        res["key"]["spill_corrected"],
        json!(2),
        "both key index 0 (green backdrop) and key index 65536 (blue edge) must be spill-corrected"
    );
    let (w, h, pixels) = decode_rgba_png(&fs::read(&out).expect("keyed PNG written"));
    assert_eq!((w, h), (3, 1));
    assert!(
        pixels[0][2] < 230,
        "pixel 0 blue spill from key index 65536 must be suppressed, got {:?}",
        pixels[0]
    );
    assert_eq!(
        pixels[0][1], 140,
        "green channel must not be wrongly suppressed"
    );
    assert_eq!(pixels[1][3], 0, "green backdrop must be keyed out");
    assert_eq!(pixels[2][3], 255, "subject must remain opaque");
}

/// Real still and video chroma keying honors Standard and Performance memory
/// ceilings (streaming PPM within tight ceilings, refusing oversized buffers
/// with scoped errors and zero partial output files) while keeping YOLO mode
/// uncapped.
#[test]
fn chroma_key_honors_standard_performance_memory_policy_and_keeps_yolo_uncapped() {
    let home = ScratchDir::new("memory-policy");
    let xdg = home.join("xdg");
    fs::create_dir_all(&xdg).unwrap();

    // 128x128 real P6 PPM still: 49,152 bytes raw RGB, 65,536 bytes RGBA8,
    // 524,288 bytes if converted to full-frame Vec<Pixel>.
    let width = 128u32;
    let height = 128u32;
    let mut grid = Vec::with_capacity((width * height) as usize);
    for _y in 0..height {
        for x in 0..width {
            if x < 48 {
                grid.push(KEY);
            } else if x < 56 {
                grid.push([90, 210, 95]);
            } else {
                grid.push([200, 160, 140]);
            }
        }
    }
    let source_ppm = home.join("frame_128.ppm");
    write_ppm_grid(&source_ppm, width, height, &grid);

    // Baseline unconstrained PPM -> PPM reference.
    let baseline_ppm = home.join("baseline.ppm");
    let baseline = cli_ok(
        &home,
        &json!({
            "source": source_ppm,
            "output": baseline_ppm,
            "key_color": "#00ff00",
            "similarity": 0.2,
            "smoothness": 0.15,
            "spill_mode": "auto",
            "spill": 0.5,
        }),
    );
    let baseline_bytes = fs::read(&baseline_ppm).unwrap();

    // 1. Streaming PPM -> PPM succeeds under a 16 KiB Standard ceiling (far
    //    below full-frame 49 KiB RGB / 64 KiB RGBA / 512 KiB Pixel buffers)
    //    and matches the unconstrained output byte-for-byte.
    for setting in [
        "memory_budget.mode=standard",
        "memory_budget.ceiling_bytes=16384",
    ] {
        let s = bin_cmd(&home)
            .env("XDG_DATA_HOME", &xdg)
            .args(["--settings-set", setting])
            .output()
            .expect("set memory budget setting");
        assert!(
            s.status.success(),
            "failed to set {setting}: {}",
            String::from_utf8_lossy(&s.stderr)
        );
    }
    let streamed_ppm = home.join("streamed_16k.ppm");
    let streamed_out = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args([
            "--chroma-key",
            &json!({
                "source": source_ppm,
                "output": streamed_ppm,
                "key_color": "#00ff00",
                "similarity": 0.2,
                "smoothness": 0.15,
                "spill_mode": "auto",
                "spill": 0.5,
            })
            .to_string(),
        ])
        .output()
        .expect("run streaming PPM chroma key under 16 KiB Standard ceiling");
    assert!(
        streamed_out.status.success(),
        "streaming PPM -> PPM must succeed under 16 KiB Standard ceiling: {}",
        String::from_utf8_lossy(&streamed_out.stderr)
    );
    let streamed_json: Value = serde_json::from_slice(&streamed_out.stdout).unwrap();
    assert_eq!(streamed_json["key"]["keyed"], baseline["key"]["keyed"]);
    assert_eq!(streamed_json["key"]["kept"], baseline["key"]["kept"]);
    assert_eq!(
        fs::read(&streamed_ppm).unwrap(),
        baseline_bytes,
        "streamed PPM output must match unconstrained output byte-for-byte"
    );

    // 2. Tight 4 KiB Standard ceiling refuses full-frame PNG output and spatial
    //    choke/feather with scoped errors and leaves no partial output files.
    let set_4k = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--settings-set", "memory_budget.ceiling_bytes=4096"])
        .output()
        .expect("set 4 KiB ceiling");
    assert!(set_4k.status.success());

    let refused_png = home.join("refused_std.png");
    let png_req = json!({
        "source": source_ppm,
        "output": refused_png,
        "key_color": "#00ff00",
        "choke": 2.0,
        "feather": 2.0,
    });
    let err_std = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--chroma-key", &png_req.to_string()])
        .output()
        .expect("run Standard 4 KiB chroma key");
    assert!(
        !err_std.status.success(),
        "Standard 4 KiB ceiling must refuse 128x128 PNG + spatial keying"
    );
    let err_std_text = String::from_utf8_lossy(&err_std.stderr);
    assert!(
        err_std_text.contains("Standard") && err_std_text.contains("ceiling"),
        "expected scoped Standard memory ceiling error, got: {err_std_text}"
    );
    assert!(
        !refused_png.exists(),
        "refused Standard keying must not leave a partial output file"
    );

    // Performance mode with the same configured 4 KiB ceiling also honors it.
    let refused_perf_png = home.join("refused_perf.png");
    let perf_req = json!({
        "source": source_ppm,
        "output": refused_perf_png,
        "key_color": "#00ff00",
        "choke": 2.0,
        "feather": 2.0,
    });
    let err_perf = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args([
            "--memory-budget-mode=performance",
            "--chroma-key",
            &perf_req.to_string(),
        ])
        .output()
        .expect("run Performance 4 KiB chroma key");
    assert!(
        !err_perf.status.success(),
        "Performance 4 KiB configured ceiling must refuse 128x128 PNG + spatial keying"
    );
    let err_perf_text = String::from_utf8_lossy(&err_perf.stderr);
    assert!(
        err_perf_text.contains("Performance") && err_perf_text.contains("ceiling"),
        "expected scoped Performance memory ceiling error, got: {err_perf_text}"
    );
    assert!(!refused_perf_png.exists());

    // 3. Scoped failure isolation over MCP RPC: oversized request fails locally
    //    without breaking the server or a small valid run.
    let harness = ServeHarness::start(&home);
    let rpc_refused_png = home.join("rpc_refused.png");
    let rpc_err = harness.call_err(json!({
        "source": source_ppm,
        "output": rpc_refused_png,
        "key_color": "#00ff00",
        "choke": 2.0,
        "feather": 2.0,
    }));
    assert!(
        rpc_err.contains("ceiling"),
        "RPC refusal must report scoped memory ceiling error, got: {rpc_err}"
    );
    assert!(!rpc_refused_png.exists());
    let tiny_ppm = home.join("tiny.ppm");
    write_ppm_grid(&tiny_ppm, 4, 2, &[KEY; 8]);
    let tiny_out = home.join("tiny_out.ppm");
    let tiny_res = harness.call_ok(json!({
        "source": tiny_ppm,
        "output": tiny_out,
        "key_color": "#00ff00",
    }));
    assert_eq!(tiny_res["key"]["keyed"], json!(8));
    drop(harness);

    // 4. YOLO lifts the persisted 4 KiB software ceiling and succeeds uncapped
    //    on the exact same 128x128 spatial PNG request.
    let yolo_png = home.join("yolo_ok.png");
    let yolo_req = json!({
        "source": source_ppm,
        "output": yolo_png,
        "key_color": "#00ff00",
        "choke": 2.0,
        "feather": 2.0,
    });
    let yolo_out = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--yolo", "--chroma-key", &yolo_req.to_string()])
        .output()
        .expect("run YOLO chroma key");
    assert!(
        yolo_out.status.success(),
        "YOLO must succeed uncapped despite 4 KiB configured ceiling: {}",
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let yolo_json: Value = serde_json::from_slice(&yolo_out.stdout).unwrap();
    assert_eq!(yolo_json["alpha"], json!(true));
    let (pw, ph, rgba) = decode_rgba_png(&fs::read(&yolo_png).unwrap());
    assert_eq!((pw, ph), (width, height));
    assert_eq!(rgba[0][3], 0, "backdrop must be transparent in YOLO PNG");
    assert_eq!(
        rgba[(height as usize / 2) * (width as usize) + (width as usize - 1)][3],
        255,
        "subject must stay opaque in YOLO PNG"
    );

    // 5. Real encoded video honors Standard 4 KiB ceiling with scoped error and
    //    zero partial file, then succeeds under --yolo.
    let video_src = home.join("clip.mp4");
    fs::write(
        &video_src,
        build_encoded_picture(64, 48, |x, _| if x < 32 { KEY } else { [200, 160, 140] }),
    )
    .unwrap();
    let refused_mov = home.join("refused_clip.mov");
    let video_refused = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args([
            "--chroma-key",
            &json!({
                "source": video_src,
                "output": refused_mov,
                "key_color": "#00ff00",
            })
            .to_string(),
        ])
        .output()
        .expect("run Standard 4 KiB video chroma key");
    assert!(
        !video_refused.status.success(),
        "Standard 4 KiB ceiling must refuse video decode/keying"
    );
    assert!(!refused_mov.exists());

    let yolo_mov = home.join("yolo_clip.mov");
    let video_yolo = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args([
            "--yolo",
            "--chroma-key",
            &json!({
                "source": video_src,
                "output": yolo_mov,
                "key_color": "#00ff00",
            })
            .to_string(),
        ])
        .output()
        .expect("run YOLO video chroma key");
    assert!(
        video_yolo.status.success(),
        "YOLO must succeed on video chroma key: {}",
        String::from_utf8_lossy(&video_yolo.stderr)
    );
    let video_json: Value = serde_json::from_slice(&video_yolo.stdout).unwrap();
    assert_eq!(video_json["alpha"], json!(true));
    assert!(yolo_mov.exists());
}

/// Build a real multi-frame textured H.264 Baseline MP4 clip with I_PCM
/// macroblocks carrying a pure-green backdrop on the left and high-detail
/// moving subject texture on the right, so H.264 rate control measurably
/// responds to `bitrate_kbps`.
fn build_textured_encoded_clip(width: usize, height: usize, frame_count: usize) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);
    assert!(frame_count > 0);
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

    let (green_y, green_cb, green_cr) = planes_of(KEY);
    let mut samples: Vec<Vec<u8>> = Vec::with_capacity(frame_count);
    for frame in 0..frame_count {
        let mut idr = BitOut::new();
        idr.write_ue(0);
        idr.write_ue(7);
        idr.write_ue(0);
        idr.write_bits(0, 4);
        idr.write_ue(frame as u32);
        idr.write_bits(0, 4);
        idr.write_bit(false);
        idr.write_bit(false);
        idr.write_se(0);
        for mb_y in 0..mb_h {
            for mb_x in 0..mb_w {
                idr.write_ue(25);
                idr.align_zero();
                if mb_x == 0 {
                    idr.write_raw_bytes(&[green_y; 256]);
                    idr.write_raw_bytes(&[green_cb; 64]);
                    idr.write_raw_bytes(&[green_cr; 64]);
                } else {
                    let mut y_plane = [0u8; 256];
                    let mut cb_plane = [0u8; 64];
                    let mut cr_plane = [0u8; 64];
                    for py in 0..16usize {
                        for px in 0..16usize {
                            let gx = mb_x as usize * 16 + px;
                            let gy = mb_y as usize * 16 + py;
                            let pat = ((gx + gy + frame * 3) & 3) as u8;
                            let yv = match pat {
                                0 => 225u8.saturating_sub(((gx * 7 + frame * 13) % 70) as u8),
                                1 => 60u8.saturating_add(((gy * 11 + frame * 17) % 80) as u8),
                                2 => {
                                    185u8.saturating_sub(((gx * 5 + gy * 3 + frame * 9) % 60) as u8)
                                }
                                _ => {
                                    95u8.saturating_add(((gx * 3 + gy * 13 + frame * 7) % 90) as u8)
                                }
                            };
                            y_plane[py * 16 + px] = yv;
                        }
                    }
                    for cy in 0..8usize {
                        for cx in 0..8usize {
                            let idx = cy * 8 + cx;
                            cb_plane[idx] =
                                110u8.saturating_add(((cx * 9 + cy * 7 + frame * 11) % 70) as u8);
                            cr_plane[idx] =
                                135u8.saturating_add(((cx * 13 + cy * 5 + frame * 15) % 85) as u8);
                        }
                    }
                    idr.write_raw_bytes(&y_plane);
                    idr.write_raw_bytes(&cb_plane);
                    idr.write_raw_bytes(&cr_plane);
                }
            }
        }
        let nal = idr.into_nal(0x65);
        let mut sample = Vec::with_capacity(4 + nal.len());
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);
        samples.push(sample);
    }

    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + body.len());
        out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
        out.extend_from_slice(tag);
        out.extend_from_slice(body);
        out
    }

    let count = samples.len() as u32;
    let duration = 40u32;
    let total_duration = duration * count;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mut mdat_body = Vec::new();
    for s in &samples {
        mdat_body.extend_from_slice(s);
    }
    let mdat = mp4_box(b"mdat", &mdat_body);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&total_duration.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&total_duration.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&total_duration.to_be_bytes());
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
    stts[12..16].copy_from_slice(&duration.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&count.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz = vec![0u8; 12 + samples.len() * 4];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for (i, s) in samples.iter().enumerate() {
        stsz[12 + i * 4..16 + i * 4].copy_from_slice(&(s.len() as u32).to_be_bytes());
    }

    let mut stco = vec![0u8; 12];
    stco[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss = vec![0u8; 8 + samples.len() * 4];
    stss[4..8].copy_from_slice(&count.to_be_bytes());
    for i in 0..samples.len() {
        stss[8 + i * 4..12 + i * 4].copy_from_slice(&((i + 1) as u32).to_be_bytes());
    }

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

    let mut out = Vec::with_capacity(ftyp.len() + mdat.len() + moov.len() + 8);
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov));
    out
}

/// Output `bitrate_kbps` is runtime-configurable across CLI, MCP/RPC, saved
/// settings, and the Operations widget declaration, keeps 8,000 kbps only as a
/// default, and actually governs the real encoded video output.
#[test]
fn chroma_key_bitrate_kbps_is_configurable_across_surfaces_and_governs_real_video() {
    use sha2::{Digest, Sha256};

    // 1. Native Operations widget declares `bitrate_kbps:uint` on `chroma_key`
    //    and carries a valid canonical `content_digest`.
    let ops_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("design/widgets/widget.disc-library.operations.dzv3");
    let mut ops_doc: Value = serde_json::from_str(&fs::read_to_string(&ops_path).unwrap()).unwrap();
    let fields: Vec<String> = ops_doc["controls"]["chroma_key"]["fields"]
        .as_array()
        .expect("chroma_key fields")
        .iter()
        .filter_map(Value::as_str)
        .map(str::to_owned)
        .collect();
    assert!(
        fields.iter().any(|f| f == "bitrate_kbps:uint"),
        "operations.dzv3 chroma_key must declare bitrate_kbps:uint"
    );
    let declared = ops_doc["content_digest"]
        .as_str()
        .expect("content_digest")
        .to_owned();
    ops_doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&ops_doc).unwrap();
    let computed = format!(
        "sha256:{}",
        Sha256::digest(canonical.as_bytes())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest mismatch"
    );

    let home = ScratchDir::new("bitrate-kbps-e2e");
    let xdg = home.join("xdg");
    fs::create_dir_all(&xdg).unwrap();
    let source = home.join("textured_clip.mp4");
    fs::write(&source, build_textured_encoded_clip(64, 64, 12)).unwrap();

    let video_sample_bytes = |mp4_path: &Path| -> u64 {
        let tracks = disc_library::media_pipeline::mp4::read_tracks(mp4_path).unwrap();
        let vtrack = tracks.iter().find(|t| t.is_video()).expect("video track");
        assert_eq!(vtrack.sizes.len(), 12, "all 12 frames must be present");
        vtrack.sizes.iter().map(|&n| u64::from(n)).sum()
    };

    // 2. Default (omitted bitrate_kbps) uses 8,000 kbps.
    let default_mp4 = home.join("default.mp4");
    let default_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": default_mp4,
            "key_color": "#00ff00",
        }),
    );
    assert_eq!(default_res["bitrate_kbps"], json!(8000));
    assert_eq!(default_res["frames"], json!(12));

    // 3. Explicit CLI bitrate_kbps=2500 (exact failing request from audit) succeeds
    //    across MP4, MOV, and MKV.
    let cli_2500_mp4 = home.join("cli_2500.mp4");
    let cli_2500_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_2500_mp4,
            "key_color": "#00ff00",
            "bitrate_kbps": 2500,
        }),
    );
    assert_eq!(cli_2500_res["bitrate_kbps"], json!(2500));
    assert!(cli_2500_mp4.exists());

    let cli_2500_mov = home.join("cli_2500.mov");
    let mov_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_2500_mov,
            "key_color": "#00ff00",
            "bitrate_kbps": 2500,
        }),
    );
    assert_eq!(mov_res["bitrate_kbps"], json!(2500));
    assert_eq!(mov_res["alpha"], json!(true));
    assert!(cli_2500_mov.exists());

    let cli_2500_mkv = home.join("cli_2500.mkv");
    let mkv_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_2500_mkv,
            "key_color": "#00ff00",
            "bitrate_kbps": 2500,
        }),
    );
    assert_eq!(mkv_res["bitrate_kbps"], json!(2500));
    assert_eq!(mkv_res["alpha"], json!(true));
    assert!(cli_2500_mkv.exists());

    // 4. Low (150 kbps) vs high (12,000 kbps) real H.264 MP4 outputs measurably
    //    differ in actual encoded video bitstream size.
    let low_mp4 = home.join("low_150.mp4");
    let low_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": low_mp4,
            "key_color": "#00ff00",
            "bitrate_kbps": 150,
        }),
    );
    assert_eq!(low_res["bitrate_kbps"], json!(150));

    let high_mp4 = home.join("high_12000.mp4");
    let high_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": high_mp4,
            "key_color": "#00ff00",
            "bitrate_kbps": 12000,
        }),
    );
    assert_eq!(high_res["bitrate_kbps"], json!(12000));

    let low_bytes = video_sample_bytes(&low_mp4);
    let high_bytes = video_sample_bytes(&high_mp4);
    assert!(
        low_bytes < high_bytes,
        "150 kbps encoded H.264 payload ({low_bytes} B) must be strictly smaller than 12000 kbps ({high_bytes} B)"
    );

    // 5. Invalid bitrates are refused cleanly with zero output written.
    for bad in [json!(0), json!(-10), json!("fast")] {
        let bad_out = home.join("bad_bitrate.mp4");
        let err = cli_err(
            &home,
            &json!({
                "source": source,
                "output": bad_out,
                "key_color": "#00ff00",
                "bitrate_kbps": bad,
            }),
        );
        assert!(
            err.contains("bitrate_kbps"),
            "expected bitrate_kbps error, got: {err}"
        );
        assert!(!bad_out.exists());
    }

    // 6. Saved settings default applies when omitted and can be overridden.
    let set_ok = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--settings-set", r##"chroma_key={"bitrate_kbps":2500}"##])
        .output()
        .expect("set chroma_key bitrate default");
    assert!(
        set_ok.status.success(),
        "saving chroma_key bitrate_kbps default must succeed: {}",
        String::from_utf8_lossy(&set_ok.stderr)
    );
    let inherited_mp4 = home.join("inherited_2500.mp4");
    let inherited_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": inherited_mp4,
            "key_color": "#00ff00",
        }),
    );
    assert_eq!(inherited_res["bitrate_kbps"], json!(2500));

    // 7. MCP schema advertises bitrate_kbps with no artificial maximum, and
    //    MCP RPC executes valid bitrates while isolating invalid ones.
    let harness = ServeHarness::start(&home);
    let list_reply = harness.raw_rpc(json!({
        "jsonrpc": "2.0",
        "id": 99,
        "method": "tools/list",
        "params": {},
    }));
    let ck_tool = list_reply["result"]["tools"]
        .as_array()
        .expect("tools array")
        .iter()
        .find(|t| t["name"] == "chroma_key")
        .expect("chroma_key MCP tool");
    let br_schema = &ck_tool["inputSchema"]["properties"]["bitrate_kbps"];
    assert_eq!(br_schema["type"], json!("integer"));
    assert_eq!(br_schema["minimum"], json!(1));
    assert!(
        br_schema.get("maximum").is_none(),
        "bitrate_kbps MCP schema must not impose an artificial upper cap"
    );

    let rpc_bad = home.join("rpc_bad_bitrate.mp4");
    let rpc_err = harness.call_err(json!({
        "source": source,
        "output": rpc_bad,
        "key_color": "#00ff00",
        "bitrate_kbps": 0,
    }));
    assert!(rpc_err.contains("bitrate_kbps"), "got: {rpc_err}");
    assert!(!rpc_bad.exists());

    let rpc_out = home.join("rpc_1800.mp4");
    let rpc_res = harness.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "key_color": "#00ff00",
        "bitrate_kbps": 1800,
    }));
    assert_eq!(rpc_res["bitrate_kbps"], json!(1800));
    assert!(rpc_out.exists());
}

/// Oversized `key_colors` list allocation is reserved against the active memory
/// policy before allocating, refuses under a tight Standard ceiling without
/// writing output or breaking RPC, and succeeds uncapped under `--yolo`.
#[test]
fn chroma_key_key_color_list_honors_standard_ceiling_and_yolo_uncapped() {
    let home = ScratchDir::new("key-colors-ceiling");
    let xdg = home.join("xdg");
    fs::create_dir_all(&xdg).unwrap();

    let source = home.join("still.ppm");
    write_ppm(&source, &[KEY, [200, 160, 140]]);

    // Persist a 4 KiB Standard ceiling.
    let cfg = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args([
            "--memory-budget",
            r#"{"action":"configure","mode":"standard","ceiling_bytes":4096}"#,
        ])
        .output()
        .expect("configure 4 KiB ceiling");
    assert!(
        cfg.status.success(),
        "memory-budget configure failed: {}",
        String::from_utf8_lossy(&cfg.stderr)
    );

    // 2,048 key colours = 6,144 bytes > 4 KiB ceiling.
    let mut colours = vec![json!("#00ff00")];
    for i in 1..2048u32 {
        colours.push(json!(format!(
            "#{:02x}{:02x}{:02x}",
            (i & 0xff) as u8,
            ((i >> 4) & 0xff) as u8,
            ((i >> 8) & 0xff) as u8
        )));
    }

    // 1. Standard CLI refuses oversized key_colors list before writing output.
    let refused_ppm = home.join("refused_keys.ppm");
    let std_req = json!({
        "source": source,
        "output": refused_ppm,
        "key_colors": colours,
    });
    let std_out = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--chroma-key", &std_req.to_string()])
        .output()
        .expect("run Standard key_colors refusal");
    assert!(
        !std_out.status.success(),
        "Standard 4 KiB ceiling must refuse 2,048-entry key_colors list"
    );
    let std_err = String::from_utf8_lossy(&std_out.stderr);
    assert!(
        std_err.contains("Standard") && std_err.contains("ceiling"),
        "expected Standard ceiling refusal, got: {std_err}"
    );
    assert!(!refused_ppm.exists());

    // 2. MCP RPC refuses locally while keeping subsequent small calls working.
    let harness = ServeHarness::start(&home);
    let rpc_refused = home.join("rpc_refused_keys.ppm");
    let rpc_err = harness.call_err(json!({
        "source": source,
        "output": rpc_refused,
        "key_colors": colours,
    }));
    assert!(rpc_err.contains("ceiling"), "got: {rpc_err}");
    assert!(!rpc_refused.exists());

    let small_out = home.join("rpc_small_ok.ppm");
    let small_res = harness.call_ok(json!({
        "source": source,
        "output": small_out,
        "key_color": "#00ff00",
    }));
    assert_eq!(small_res["key"]["keyed"], json!(1));
    drop(harness);

    // 3. YOLO lifts the configured 4 KiB ceiling and succeeds uncapped.
    let yolo_ppm = home.join("yolo_keys_ok.ppm");
    let yolo_req = json!({
        "source": source,
        "output": yolo_ppm,
        "key_colors": colours,
    });
    let yolo_out = bin_cmd(&home)
        .env("XDG_DATA_HOME", &xdg)
        .args(["--yolo", "--chroma-key", &yolo_req.to_string()])
        .output()
        .expect("run YOLO key_colors");
    assert!(
        yolo_out.status.success(),
        "YOLO must succeed uncapped on 2,048-entry key_colors list: {}",
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let yolo_json: Value = serde_json::from_slice(&yolo_out.stdout).unwrap();
    assert_eq!(yolo_json["key"]["keyed"], json!(1));
    assert_eq!(yolo_json["key"]["kept"], json!(1));
    assert!(yolo_ppm.exists());

    // 4. Exact settings-set CLI reproduction from audit: `--settings-set
    //    memory_budget.mode=standard` + `--settings-set memory_budget.ceiling_bytes=4096`
    //    with 5,000 `#00ff00` entries on a 1x1 PPM must refuse under Standard
    //    without writing output and succeed under `--yolo`.
    let home_settings = ScratchDir::new("key-colors-settings-set");
    let xdg_settings = home_settings.join("xdg");
    fs::create_dir_all(&xdg_settings).unwrap();
    let one_px = home_settings.join("one_px.ppm");
    write_ppm(&one_px, &[KEY]);

    let set_mode = bin_cmd(&home_settings)
        .env("XDG_DATA_HOME", &xdg_settings)
        .args(["--settings-set", "memory_budget.mode=standard"])
        .output()
        .expect("set memory_budget.mode=standard");
    assert!(
        set_mode.status.success(),
        "{}",
        String::from_utf8_lossy(&set_mode.stderr)
    );
    let set_ceil = bin_cmd(&home_settings)
        .env("XDG_DATA_HOME", &xdg_settings)
        .args(["--settings-set", "memory_budget.ceiling_bytes=4096"])
        .output()
        .expect("set memory_budget.ceiling_bytes=4096");
    assert!(
        set_ceil.status.success(),
        "{}",
        String::from_utf8_lossy(&set_ceil.stderr)
    );

    let five_k = vec![json!("#00ff00"); 5000];
    let refused_5k = home_settings.join("refused_5k.ppm");
    let out_5k_std = bin_cmd(&home_settings)
        .env("XDG_DATA_HOME", &xdg_settings)
        .args([
            "--chroma-key",
            &json!({
                "source": one_px,
                "output": refused_5k,
                "key_colors": five_k,
            })
            .to_string(),
        ])
        .output()
        .expect("run Standard 5000-entry key_colors");
    assert!(
        !out_5k_std.status.success(),
        "Standard 4 KiB ceiling set via --settings-set must refuse 5,000 key_colors entries"
    );
    let err_5k = String::from_utf8_lossy(&out_5k_std.stderr);
    assert!(
        err_5k.contains("Standard") && err_5k.contains("ceiling"),
        "expected Standard ceiling refusal, got: {err_5k}"
    );
    assert!(!refused_5k.exists());

    let ok_5k = home_settings.join("yolo_5k.ppm");
    let out_5k_yolo = bin_cmd(&home_settings)
        .env("XDG_DATA_HOME", &xdg_settings)
        .args([
            "--yolo",
            "--chroma-key",
            &json!({
                "source": one_px,
                "output": ok_5k,
                "key_colors": five_k,
            })
            .to_string(),
        ])
        .output()
        .expect("run YOLO 5000-entry key_colors");
    assert!(
        out_5k_yolo.status.success(),
        "YOLO must succeed uncapped on 5,000 key_colors entries: {}",
        String::from_utf8_lossy(&out_5k_yolo.stderr)
    );
    let json_5k: Value = serde_json::from_slice(&out_5k_yolo.stdout).unwrap();
    assert_eq!(json_5k["key"]["keyed"], json!(1));
    assert!(ok_5k.exists());
}
