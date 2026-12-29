//! End-to-end verification of the halftone and print-style screen engine on
//! real picture material: a real P6 PPM still and a real PNG still, driven
//! over the command line and the served MCP surface. Every output byte is held
//! against a number computed here from the published geometry of the screen
//! rather than read back from the engine.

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
            "disc-library-halftone-print-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--halftone-print", &request.to_string()])
        .output()
        .expect("run disc-library --halftone-print");
    assert!(
        out.status.success(),
        "CLI halftone_print failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--halftone-print", &request.to_string()])
        .output()
        .expect("run disc-library --halftone-print");
    assert!(
        !out.status.success(),
        "CLI halftone_print was expected to refuse {request}"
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
        let res = self.call_tool("halftone_print", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC halftone_print success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("halftone_print", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC halftone_print error for {arguments}, got {res}"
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
// The published screen, computed here and never read back from the engine
// ---------------------------------------------------------------------------

/// The share of a cell a circle of the given radius covers.
fn circle_area(rank: f64) -> f64 {
    if rank <= 0.5 {
        return std::f64::consts::PI * rank * rank;
    }
    if rank >= std::f64::consts::FRAC_1_SQRT_2 {
        return 1.0;
    }
    let segment = rank * rank * (0.5 / rank).acos() - 0.5 * (rank * rank - 0.25).sqrt();
    (std::f64::consts::PI * rank * rank - 4.0 * segment).clamp(0.0, 1.0)
}

/// The share of a cell a square of the given half width covers.
fn square_area(rank: f64) -> f64 {
    (4.0 * rank * rank).min(1.0)
}

/// The share of a cell the inked shape of the given name covers at the given
/// rank. The rank is the distance of the pixel from the centre of its cell,
/// measured in the way the shape names.
fn shape_area(shape: &str, du: f64, dv: f64) -> f64 {
    match shape {
        "circle" => circle_area(du.hypot(dv)),
        "square" => square_area(du.abs().max(dv.abs())),
        _ => panic!("this check has no reference for the {shape} shape"),
    }
}

/// The position of a pixel against the centre of its cell, in cells, for a
/// screen that sits at the given angle.
fn cell_local(x: usize, y: usize, angle: f64, cell: f64) -> (f64, f64) {
    let (sine, cosine) = angle.to_radians().sin_cos();
    let u = x as f64 * cosine + y as f64 * sine;
    let v = -(x as f64) * sine + y as f64 * cosine;
    let cu = u / cell;
    let cv = v / cell;
    (cu - cu.floor() - 0.5, cv - cv.floor() - 0.5)
}

/// The one ink a monochrome screen lays down over a pixel: darker luminance
/// carries heavier ink coverage (`1 - luma`), so black pixels receive full
/// ink and white pixels remain clean paper.
fn monochrome_ink(pixel: [u8; 3], x: usize, y: usize, shape: &str, angle: f64, cell: f64) -> f64 {
    let luma = 0.2126 * f64::from(pixel[0]) / 255.0
        + 0.7152 * f64::from(pixel[1]) / 255.0
        + 0.0722 * f64::from(pixel[2]) / 255.0;
    let tone = (1.0 - luma).clamp(0.0, 1.0);
    let (du, dv) = cell_local(x, y, angle, cell);
    let area = shape_area(shape, du, dv);
    if tone > 0.0 && area <= tone {
        1.0
    } else {
        0.0
    }
}

/// The paper and the ink of one pixel, laid down one over the other.
fn compose(ink: [u8; 3], paper: [u8; 3], coverage: f64) -> [u8; 3] {
    let mut out = [0u8; 3];
    for channel in 0..3 {
        let mut value = f64::from(paper[channel]) / 255.0;
        value *= 1.0 - coverage * (1.0 - f64::from(ink[channel]) / 255.0);
        out[channel] = (value * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    out
}

/// The picture a monochrome screen lays down over a row of pixels.
fn reference_row(
    row: &[[u8; 3]],
    shape: &str,
    angle: f64,
    cell: f64,
    ink: [u8; 3],
    paper: [u8; 3],
    y: usize,
) -> Vec<[u8; 3]> {
    row.iter()
        .enumerate()
        .map(|(x, pixel)| {
            let coverage = monochrome_ink(*pixel, x, y, shape, angle, cell);
            compose(ink, paper, coverage)
        })
        .collect()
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
    at += 1;
    let body = &bytes[at..];
    let count = (width * height) as usize;
    assert_eq!(body.len(), count * 3, "the picture body is short");
    let pixels = body.chunks_exact(3).map(|p| [p[0], p[1], p[2]]).collect();
    (width, height, pixels)
}

/// The rows of a real picture, written as one PPM row each so the screen has
/// more than one row to read.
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

// ---------------------------------------------------------------------------
// The checks
// ---------------------------------------------------------------------------

/// A real still picture screened over the command line: the picture that comes
/// out carries the dots the published geometry lays down, and the receipt
/// names the screen that laid them.
#[test]
fn a_real_still_is_screened_and_the_bytes_match_the_published_geometry() {
    let home = ScratchDir::new("still");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[0u8, 0, 0]; 12],
        vec![[64, 64, 64]; 12],
        vec![[128, 128, 128]; 12],
        vec![[192, 192, 192]; 12],
        vec![[255, 255, 255]; 12],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);
    let output = home.join("screened.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "cell_size": 4,
            "angle": 45.0,
            "shape": "circle",
            "mode": "monochrome",
            "dither": "none",
        }),
    );

    let measured = &result["halftone"];
    assert_eq!(measured["mode"], json!("monochrome"));
    assert_eq!(measured["shape"], json!("circle"));
    assert_eq!(measured["dither"], json!("none"));
    assert_eq!(measured["cell_size"], json!(4));
    assert_eq!(measured["angle"], json!(45.0));
    assert_eq!(measured["ink"], json!("#000000"));
    assert_eq!(measured["paper"], json!("#ffffff"));
    assert_eq!(measured["pixels"], json!(width as u64 * height as u64));
    assert_eq!(measured["inks"][0]["name"], json!("ink"));

    let (out_width, out_height, written) = read_ppm(&output);
    assert_eq!((out_width, out_height), (width, height));
    assert!(
        written[0..12].iter().all(|px| *px == [0, 0, 0]),
        "black input row must screen to solid black ink"
    );
    assert!(
        written[48..60].iter().all(|px| *px == [255, 255, 255]),
        "white input row must screen to clean white paper"
    );

    let mut expected = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        expected.extend(reference_row(
            row,
            "circle",
            45.0,
            4.0,
            [0, 0, 0],
            [255, 255, 255],
            y,
        ));
    }
    assert_eq!(written, expected);
}

/// The screen reads a square dot the same way it reads a round one: the shape
/// of the dot is the one the request names.
#[test]
fn the_dot_shape_changes_the_picture_the_screen_lays_down() {
    let home = ScratchDir::new("shape");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[128u8, 128, 128]; 16], vec![[128, 128, 128]; 16]];
    write_ppm_rows(&source, &rows);

    let mut pictures = Vec::new();
    for shape in ["circle", "square"] {
        let output = home.join(format!("{shape}.ppm"));
        cli_ok(
            &home,
            &json!({
                "source": source,
                "output": output,
                "cell_size": 8,
                "angle": 0.0,
                "shape": shape,
            }),
        );
        let (_, _, written) = read_ppm(&output);
        pictures.push(written);
    }
    assert_ne!(
        pictures[0], pictures[1],
        "the round and the square dot laid down the same picture"
    );

    let output = home.join("expected.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "cell_size": 8,
            "angle": 0.0,
            "shape": "square",
        }),
    );
    let (_, _, written) = read_ppm(&output);
    let mut expected = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        expected.extend(reference_row(
            row,
            "square",
            0.0,
            8.0,
            [0, 0, 0],
            [255, 255, 255],
            y,
        ));
    }
    assert_eq!(written, expected);
}

/// The process inks each lay their own screen down, and the picture carries
/// the four of them.
#[test]
fn the_process_inks_lay_four_screens_down() {
    let home = ScratchDir::new("cmyk");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[200u8, 120, 60]; 12], vec![[60, 200, 120]; 12]];
    write_ppm_rows(&source, &rows);
    let output = home.join("separated.ppm");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "cell_size": 6,
            "mode": "cmyk",
            "dither": "ordered",
        }),
    );
    let measured = &result["halftone"];
    assert_eq!(measured["mode"], json!("cmyk"));
    assert_eq!(measured["inks"].as_array().map(Vec::len), Some(4));
    let names: Vec<&str> = measured["inks"]
        .as_array()
        .expect("the inks")
        .iter()
        .map(|ink| ink["name"].as_str().expect("the name"))
        .collect();
    assert_eq!(names, vec!["cyan", "magenta", "yellow", "black"]);
    assert!(measured["coverage"].as_f64().expect("the coverage") > 0.0);
    assert!(output.is_file());

    // Mixed-color CMYK reproduction: RGB (0.2, 0.4, 0.6) -> (51, 102, 153)
    // must reproduce its target average RGB across black_generation settings
    // rather than shifting toward (0.36, 0.48, 0.6).
    let mixed_source = home.join("mixed-cmyk.ppm");
    let mixed_rows = vec![vec![[51u8, 102, 153]; 96]; 96];
    write_ppm_rows(&mixed_source, &mixed_rows);
    for (tag, bg) in [("full-k", 1.0), ("half-k", 0.5)] {
        let mixed_output = home.join(format!("mixed-cmyk-{tag}.ppm"));
        cli_ok(
            &home,
            &json!({
                "source": mixed_source,
                "output": mixed_output,
                "cell_size": 8,
                "angle": 10.0,
                "mode": "cmyk",
                "dither": "none",
                "black_generation": bg,
            }),
        );
        let (w, h, pixels) = read_ppm(&mixed_output);
        assert_eq!((w, h), (96, 96));
        let count = pixels.len() as f64;
        let mean_r = pixels.iter().map(|p| f64::from(p[0]) / 255.0).sum::<f64>() / count;
        let mean_g = pixels.iter().map(|p| f64::from(p[1]) / 255.0).sum::<f64>() / count;
        let mean_b = pixels.iter().map(|p| f64::from(p[2]) / 255.0).sum::<f64>() / count;
        assert!(
            (mean_r - 0.2).abs() < 0.04
                && (mean_g - 0.4).abs() < 0.04
                && (mean_b - 0.6).abs() < 0.04,
            "CMYK mixed color reproduction shifted for {tag}: got ({mean_r:.4}, {mean_g:.4}, {mean_b:.4}), expected (0.2, 0.4, 0.6)"
        );
    }
}

/// The served surface screens the same picture the command line does.
#[test]
fn the_served_surface_screens_the_same_picture() {
    let home = ScratchDir::new("served");
    let source = home.join("picture.ppm");
    let rows = vec![vec![[90u8, 90, 90]; 12], vec![[210, 210, 210]; 12]];
    write_ppm_rows(&source, &rows);

    let cli_output = home.join("cli.ppm");
    cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "cell_size": 4,
            "angle": 30.0,
        }),
    );

    let server = ServeHarness::start(&home);
    assert!(
        server
            .tool_names()
            .iter()
            .any(|name| name == "halftone_print"),
        "the catalog does not carry the halftone screen"
    );
    let tool = server.tool("halftone_print");
    let properties = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "cell_size",
        "angle",
        "angle_step",
        "shape",
        "mode",
        "dither",
        "dither_strength",
        "intensity",
        "ink",
        "paper",
        "black_generation",
        "workers",
        "accelerator",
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
        "cell_size": 4,
        "angle": 30.0,
    }));
    assert_eq!(result["halftone"]["mode"], json!("monochrome"));
    assert_eq!(result["halftone"]["shape"], json!("circle"));

    assert_eq!(
        fs::read(&cli_output).expect("the command line picture"),
        fs::read(&served_output).expect("the served picture"),
        "the two surfaces screened the picture differently"
    );
}

/// A screen that cannot be run refuses the request and says why, over the
/// command line and over the served surface.
#[test]
fn the_screen_refuses_a_request_it_cannot_run() {
    let home = ScratchDir::new("refused");
    let source = home.join("picture.ppm");
    write_ppm(&source, &[[128u8, 128, 128]; 8]);
    let output = home.join("screened.ppm");

    let unknown = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "cell_size_typo": 4,
        }),
    );
    assert!(
        unknown.contains("cell_size_typo"),
        "the refusal did not name the field: {unknown}"
    );

    let range = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "cell_size": 0,
        }),
    );
    assert!(
        range.contains("cell_size"),
        "the refusal did not name the field: {range}"
    );

    let shape = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "shape": "hexagon",
        }),
    );
    assert!(
        shape.contains("hexagon"),
        "the refusal did not name the shape: {shape}"
    );

    let extension = cli_err(
        &home,
        &json!({
            "source": source,
            "output": home.join("screened.tiff"),
        }),
    );
    assert!(
        extension.contains("tiff") || extension.contains("extension"),
        "the refusal did not name the output: {extension}"
    );

    let server = ServeHarness::start(&home);
    let refused = server.call_err(json!({
        "source": source,
        "output": output,
        "cell_size_typo": 4,
    }));
    assert!(
        refused.contains("cell_size_typo"),
        "the served refusal did not name the field: {refused}"
    );
}

/// A real clip screened over the command line: every frame of the clip
/// carries the screen, and the receipt counts the pixels the screen covered.
#[test]
fn a_real_clip_is_screened_frame_by_frame() {
    let home = ScratchDir::new("clip");
    let source = home.join("clip.mp4");
    let encoded = build_encoded_picture(
        64,
        48,
        |x, _| {
            if x < 2 {
                [0, 0, 0]
            } else {
                [255, 255, 255]
            }
        },
    );
    fs::write(&source, &encoded).unwrap();
    let output = home.join("screened.mov");

    let result = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": output,
            "cell_size": 4,
            "angle": 45.0,
            "angle_step": 5.0,
        }),
    );

    assert_eq!(result["format"], json!("video"));
    assert_eq!(result["container"], json!("mov"));
    assert_eq!(result["width"], json!(64));
    assert_eq!(result["height"], json!(48));
    assert_eq!(result["frames"], json!(1));

    let measured = &result["halftone"];
    assert_eq!(measured["pixels"], json!(64u64 * 48));
    assert!(measured["ink_pixels"].as_u64().expect("the inked pixels") > 0);
    assert!(measured["angle_step"].as_f64().expect("the turn") > 0.0);
    assert!(output.is_file(), "the screened clip was not written");
}

// ---------------------------------------------------------------------------
// Real 16-bit and 8-bit PNG fixture helpers for precision verification
// ---------------------------------------------------------------------------

fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if (crc & 1) != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn png_adler32(data: &[u8]) -> u32 {
    let mut s1 = 1u32;
    let mut s2 = 0u32;
    for &byte in data {
        s1 = (s1 + u32::from(byte)) % 65521;
        s2 = (s2 + s1) % 65521;
    }
    (s2 << 16) | s1
}

fn push_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    out.extend_from_slice(&png_crc32(chunk_type, data).to_be_bytes());
}

fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    let mut out = vec![0x78, 0x01];
    let mut pos = 0usize;
    while pos < raw.len() {
        let len = (raw.len() - pos).min(65535);
        let is_final = pos + len == raw.len();
        out.push(if is_final { 1 } else { 0 });
        out.extend_from_slice(&(len as u16).to_le_bytes());
        out.extend_from_slice(&(!(len as u16)).to_le_bytes());
        out.extend_from_slice(&raw[pos..pos + len]);
        pos += len;
    }
    out.extend_from_slice(&png_adler32(raw).to_be_bytes());
    out
}

fn write_png_raw(
    path: &Path,
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    scanlines: &[u8],
) {
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
    push_png_chunk(&mut out, b"IHDR", &ihdr);
    let idat = zlib_stored(scanlines);
    push_png_chunk(&mut out, b"IDAT", &idat);
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).unwrap();
}

fn write_rgb16_png(path: &Path, width: usize, height: usize, pixels: &[[u16; 3]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 6));
    for y in 0..height {
        raw.push(0); // filter None
        for x in 0..width {
            let [r, g, b] = pixels[y * width + x];
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&g.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
        }
    }
    write_png_raw(path, width as u32, height as u32, 16, 2, &raw);
}

fn write_rgba16_png(path: &Path, width: usize, height: usize, pixels: &[[u16; 4]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 8));
    for y in 0..height {
        raw.push(0); // filter None
        for x in 0..width {
            let [r, g, b, a] = pixels[y * width + x];
            raw.extend_from_slice(&r.to_be_bytes());
            raw.extend_from_slice(&g.to_be_bytes());
            raw.extend_from_slice(&b.to_be_bytes());
            raw.extend_from_slice(&a.to_be_bytes());
        }
    }
    write_png_raw(path, width as u32, height as u32, 16, 6, &raw);
}

fn write_rgb8_png(path: &Path, width: usize, height: usize, pixels: &[[u8; 3]]) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 3));
    for y in 0..height {
        raw.push(0); // filter None
        for x in 0..width {
            raw.extend_from_slice(&pixels[y * width + x]);
        }
    }
    write_png_raw(path, width as u32, height as u32, 8, 2, &raw);
}

/// Inspect the PNG IHDR chunk directly to confirm width, height, bit depth,
/// and color type from the serialized file header.
fn read_png_ihdr(bytes: &[u8]) -> (u32, u32, u8, u8) {
    assert!(
        bytes.len() >= 33 && &bytes[..8] == b"\x89PNG\r\n\x1a\n",
        "invalid PNG signature"
    );
    assert_eq!(&bytes[12..16], b"IHDR", "first PNG chunk must be IHDR");
    let ihdr = &bytes[16..29];
    let width = u32::from_be_bytes([ihdr[0], ihdr[1], ihdr[2], ihdr[3]]);
    let height = u32::from_be_bytes([ihdr[4], ihdr[5], ihdr[6], ihdr[7]]);
    let bit_depth = ihdr[8];
    let color_type = ihdr[9];
    (width, height, bit_depth, color_type)
}

/// Reference 16-bit halftone computation matching the published screen
/// geometry and straight-alpha subtractive paper/ink composition at full
/// 16-bit precision.
fn reference_monochrome_16(
    pixel: [u16; 4],
    x: usize,
    y: usize,
    shape: &str,
    angle: f64,
    cell: f64,
    ink: [u8; 3],
    paper: [u8; 3],
) -> [u16; 4] {
    let r = f64::from(pixel[0]) / 65535.0;
    let g = f64::from(pixel[1]) / 65535.0;
    let b = f64::from(pixel[2]) / 65535.0;
    let luma = 0.2126 * r + 0.7152 * g + 0.0722 * b;
    let tone = (1.0 - luma).clamp(0.0, 1.0);
    let (du, dv) = cell_local(x, y, angle, cell);
    let area = shape_area(shape, du, dv);
    let coverage = if tone > 0.0 && area <= tone { 1.0 } else { 0.0 };
    let mut out = [0u16; 4];
    for c in 0..3 {
        let mut value = f64::from(paper[c]) / 255.0;
        value *= 1.0 - coverage * (1.0 - f64::from(ink[c]) / 255.0);
        out[c] = (value * 65535.0).round().clamp(0.0, 65535.0) as u16;
    }
    out[3] = pixel[3];
    out
}

/// A real 16-bit PNG preserves bit depth 16 and exact 16-bit sample values
/// end-to-end across both 16-bit RGB and 16-bit RGBA inputs, while 8-bit PNG
/// inputs continue to emit 8-bit PNGs.
#[test]
fn a_sixteen_bit_png_preserves_sixteen_bit_sample_precision_end_to_end() {
    let home = ScratchDir::new("png16");

    // 1. 16-bit RGB PNG (16/2) with custom ink & paper whose subtractive
    // product yields exact non-8-bit-quantized 16-bit sample values.
    let width = 8usize;
    let height = 4usize;
    let mut rgb16_pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let level: u16 = match y {
                0 => 0,
                1 => 32768,
                2 => 49152,
                _ => 65535,
            };
            let tweak = ((x as u16) * 137).min(65535 - level);
            rgb16_pixels.push([level + tweak, level, level]);
        }
    }
    let src_rgb16 = home.join("source-rgb16.png");
    let out_rgb16 = home.join("screened-rgb16.png");
    write_rgb16_png(&src_rgb16, width, height, &rgb16_pixels);

    let res_rgb16 = cli_ok(
        &home,
        &json!({
            "source": src_rgb16,
            "output": out_rgb16,
            "cell_size": 4,
            "angle": 0.0,
            "shape": "circle",
            "mode": "monochrome",
            "dither": "none",
            "ink": "#804020",
            "paper": "#c0a080",
        }),
    );
    assert_eq!(res_rgb16["format"], json!("png"));
    assert_eq!(res_rgb16["bit_depth"], json!(16));
    assert_eq!(res_rgb16["alpha"], json!(false));

    let out_bytes = fs::read(&out_rgb16).expect("read 16-bit RGB PNG output");
    assert_eq!(
        read_png_ihdr(&out_bytes),
        (width as u32, height as u32, 16, 2),
        "16-bit RGB PNG must preserve IHDR bit_depth=16 and color_type=2"
    );
    let decoded = disc_library::jpeg2000::image_io::decode_png(&out_bytes)
        .expect("decode 16-bit RGB PNG output");
    assert_eq!((decoded.width, decoded.height), (width, height));
    assert_eq!(decoded.components.len(), 3);
    for comp in &decoded.components {
        assert_eq!(comp.bit_depth, 16, "every decoded component must be 16-bit");
    }

    let mut saw_non_8bit_quantized_ink = false;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let src = rgb16_pixels[idx];
            let expected = reference_monochrome_16(
                [src[0], src[1], src[2], 65535],
                x,
                y,
                "circle",
                0.0,
                4.0,
                [0x80, 0x40, 0x20],
                [0xc0, 0xa0, 0x80],
            );
            let actual = [
                decoded.components[0].samples[idx] as u16,
                decoded.components[1].samples[idx] as u16,
                decoded.components[2].samples[idx] as u16,
            ];
            assert_eq!(
                actual,
                [expected[0], expected[1], expected[2]],
                "16-bit RGB sample mismatch at ({x}, {y})"
            );
            if actual[0] == 24769 && actual[1] == 10320 && actual[2] == 4128 {
                assert_ne!(actual[0] % 257, 0);
                assert_ne!(actual[1] % 257, 0);
                assert_ne!(actual[2] % 257, 0);
                saw_non_8bit_quantized_ink = true;
            }
        }
    }
    assert!(
        saw_non_8bit_quantized_ink,
        "regression test must verify true non-8-bit-quantized 16-bit inked RGB samples"
    );

    // 2. 16-bit RGBA PNG (16/6) with a non-8-bit-quantized 16-bit alpha value
    // (40123, where 40123 % 257 = 31) verifies exact 16-bit alpha preservation
    // and straight-alpha RGB (ink RGB is unpremultiplied, so compositing over
    // white applies alpha once: 65535 - 40123 = 25412, not twice).
    let alpha16: u16 = 40123;
    assert_ne!(alpha16 % 257, 0);
    let mut rgba16_pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for _x in 0..width {
            let level: u16 = if y < 2 { 0 } else { 65535 };
            rgba16_pixels.push([level, level, level, alpha16]);
        }
    }
    let src_rgba16 = home.join("source-rgba16.png");
    let out_rgba16 = home.join("screened-rgba16.png");
    write_rgba16_png(&src_rgba16, width, height, &rgba16_pixels);

    let res_rgba16 = cli_ok(
        &home,
        &json!({
            "source": src_rgba16,
            "output": out_rgba16,
            "cell_size": 4,
            "angle": 0.0,
            "shape": "circle",
            "mode": "monochrome",
            "dither": "none",
            "ink": "#000000",
            "paper": "#ffffff",
        }),
    );
    assert_eq!(res_rgba16["format"], json!("png"));
    assert_eq!(res_rgba16["bit_depth"], json!(16));
    assert_eq!(res_rgba16["alpha"], json!(true));

    let out_rgba_bytes = fs::read(&out_rgba16).expect("read 16-bit RGBA PNG output");
    assert_eq!(
        read_png_ihdr(&out_rgba_bytes),
        (width as u32, height as u32, 16, 6),
        "16-bit RGBA PNG must preserve IHDR bit_depth=16 and color_type=6"
    );
    let decoded_rgba = disc_library::jpeg2000::image_io::decode_png(&out_rgba_bytes)
        .expect("decode 16-bit RGBA PNG output");
    assert_eq!((decoded_rgba.width, decoded_rgba.height), (width, height));
    assert_eq!(decoded_rgba.components.len(), 4);
    for comp in &decoded_rgba.components {
        assert_eq!(comp.bit_depth, 16);
    }

    let mut saw_straight_alpha_ink = false;
    let mut saw_straight_alpha_paper = false;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let expected = reference_monochrome_16(
                rgba16_pixels[idx],
                x,
                y,
                "circle",
                0.0,
                4.0,
                [0, 0, 0],
                [255, 255, 255],
            );
            let actual = [
                decoded_rgba.components[0].samples[idx] as u16,
                decoded_rgba.components[1].samples[idx] as u16,
                decoded_rgba.components[2].samples[idx] as u16,
                decoded_rgba.components[3].samples[idx] as u16,
            ];
            assert_eq!(
                actual, expected,
                "16-bit RGBA sample mismatch at ({x}, {y})"
            );
            assert_eq!(
                actual[3], alpha16,
                "16-bit alpha must be preserved verbatim"
            );
            if y < 2 {
                // Black rows receive solid straight-alpha black ink [0, 0, 0];
                // compositing over white applies alpha once -> 65535 - 40123 = 25412.
                assert_eq!(actual[0], 0);
                let a = f64::from(actual[3]) / 65535.0;
                let composited = (a * f64::from(actual[0]) + (1.0 - a) * 65535.0).round() as u16;
                assert_eq!(composited, 25412);
                saw_straight_alpha_ink = true;
            } else {
                assert_eq!(actual[0], 65535);
                saw_straight_alpha_paper = true;
            }
        }
    }
    assert!(
        saw_straight_alpha_ink && saw_straight_alpha_paper,
        "regression test must verify straight-alpha 16-bit ink and paper samples"
    );

    // 3. Existing 8-bit PNG behavior remains intact (emits bit_depth=8 PNG).
    let rgb8_pixels = vec![[128u8, 128, 128]; width * height];
    let src_rgb8 = home.join("source-rgb8.png");
    let out_rgb8 = home.join("screened-rgb8.png");
    write_rgb8_png(&src_rgb8, width, height, &rgb8_pixels);
    let res_rgb8 = cli_ok(
        &home,
        &json!({
            "source": src_rgb8,
            "output": out_rgb8,
            "cell_size": 4,
            "angle": 0.0,
            "shape": "circle",
        }),
    );
    assert_eq!(res_rgb8["format"], json!("png"));
    assert_eq!(res_rgb8["bit_depth"], json!(8));
    let out_rgb8_bytes = fs::read(&out_rgb8).expect("read 8-bit PNG output");
    assert_eq!(
        read_png_ihdr(&out_rgb8_bytes),
        (width as u32, height as u32, 8, 6),
        "8-bit PNG input must keep emitting 8-bit RGBA PNG"
    );
}

#[test]
fn diffusion_budget_refusal_is_scoped_on_cli_and_served_rpc() {
    let home = ScratchDir::new("diffusion-budget");
    let source = home.join("wide.ppm");
    write_ppm_rows(&source, &vec![vec![[64, 128, 192]; 8192]; 2]);
    // The CMYK diffusion rows alone fit, but not alongside the decoded PPM.
    let ceiling = 8192 * 4 * 2 * 8;
    let saved = bin_cmd(&home)
        .args([
            "--settings-set",
            &format!("memory_budget.ceiling_bytes={ceiling}"),
        ])
        .output()
        .unwrap();
    assert!(
        saved.status.success(),
        "{}",
        String::from_utf8_lossy(&saved.stderr)
    );
    let output = home.join("screen.ppm");
    let mut request = json!({
        "source": source, "output": output, "mode": "cmyk", "dither": "error_diffusion"
    });
    let err = cli_err(&home, &request);
    assert!(
        err.contains("diffusion") && err.contains("ceiling"),
        "{err}"
    );
    assert!(!output.exists());

    let server = ServeHarness::start(&home);
    let err = server.call_err(request.clone());
    assert!(
        err.contains("diffusion") && err.contains("ceiling"),
        "{err}"
    );
    assert!(!output.exists());
    let other = server.call_tool(
        "color_scopes",
        json!({"action": "measure", "source": source, "scopes": "histogram", "histogram_bins": 256}),
    );
    assert_eq!(other["isError"], false, "{other}");
    assert_eq!(
        other["structuredContent"]["scopes"]["histogram"]["bins"],
        256
    );
    request["dither"] = json!("ordered");
    let result = server.call_ok(request.clone());
    assert_eq!(result["halftone"]["pixels"], 8192 * 2);
    assert_eq!(read_ppm(&output).2.len(), 8192 * 2);

    request["dither"] = json!("error_diffusion");
    request["output"] = json!(home.join("uncapped.ppm"));
    let uncapped = bin_cmd(&home)
        .args(["--yolo", "--halftone-print", &request.to_string()])
        .output()
        .unwrap();
    assert!(
        uncapped.status.success(),
        "{}",
        String::from_utf8_lossy(&uncapped.stderr)
    );
    let result: Value = serde_json::from_slice(&uncapped.stdout).unwrap();
    assert_eq!(result["halftone"]["pixels"], 8192 * 2);
    assert_eq!(result["halftone"]["dither"], "error_diffusion");

    let tight = bin_cmd(&home)
        .args(["--settings-set", "memory_budget.ceiling_bytes=1024"])
        .output()
        .unwrap();
    assert!(
        tight.status.success(),
        "{}",
        String::from_utf8_lossy(&tight.stderr)
    );
    request["output"] = json!(home.join("too-small.ppm"));
    let err = cli_err(&home, &request);
    assert!(err.contains("Halftone") && err.contains("90112"), "{err}");
    assert!(!home.join("too-small.ppm").exists());
}

/// Requests with `cell_size` and `workers` above 64 succeed end-to-end over
/// both CLI and served MCP RPC with no artificial cap in the published schema,
/// and a scoped error leaves no partial output and does not impair later calls.
#[test]
fn cell_size_and_workers_above_64_work_over_cli_and_rpc() {
    let home = ScratchDir::new("uncapped");
    let source = home.join("picture.ppm");
    let rows = vec![
        vec![[32u8, 32, 32]; 16],
        vec![[128, 128, 128]; 16],
        vec![[224, 224, 224]; 16],
        vec![[128, 128, 128]; 16],
    ];
    let (width, height) = write_ppm_rows(&source, &rows);

    let cli_output = home.join("cli-uncapped.ppm");
    let cli_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_output,
            "cell_size": 96,
            "angle": 0.0,
            "shape": "circle",
            "mode": "monochrome",
            "dither": "none",
            "workers": 96,
        }),
    );
    assert_eq!(cli_res["halftone"]["cell_size"], json!(96));
    assert_eq!(
        cli_res["halftone"]["pixels"],
        json!(width as u64 * height as u64)
    );

    let mut expected = Vec::new();
    for (y, row) in rows.iter().enumerate() {
        expected.extend(reference_row(
            row,
            "circle",
            0.0,
            96.0,
            [0, 0, 0],
            [255, 255, 255],
            y,
        ));
    }
    let (_, _, cli_written) = read_ppm(&cli_output);
    assert_eq!(cli_written, expected);

    let server = ServeHarness::start(&home);
    let tool = server.tool("halftone_print");
    let props = &tool["inputSchema"]["properties"];
    assert!(
        props["workers"].get("maximum").is_none(),
        "served schema must not cap workers: {}",
        props["workers"]
    );
    assert!(
        props["cell_size"].get("maximum").is_none(),
        "served schema must not cap cell_size: {}",
        props["cell_size"]
    );

    // Scoped failure publishes no output file and leaves the server healthy.
    let failed_output = home.join("should-not-exist.ppm");
    let refused = server.call_err(json!({
        "source": source,
        "output": failed_output,
        "cell_size": 0,
    }));
    assert!(refused.contains("cell_size"), "{refused}");
    assert!(
        !failed_output.exists(),
        "scoped failure must not publish any output file"
    );

    let rpc_output = home.join("rpc-uncapped.ppm");
    let rpc_res = server.call_ok(json!({
        "source": source,
        "output": rpc_output,
        "cell_size": 96,
        "angle": 0.0,
        "shape": "circle",
        "mode": "monochrome",
        "dither": "none",
        "workers": 96,
    }));
    assert_eq!(rpc_res["halftone"]["cell_size"], json!(96));
    assert_eq!(
        fs::read(&cli_output).unwrap(),
        fs::read(&rpc_output).unwrap()
    );

    // YOLO public CLI execution on 128 rows with workers=96 executes all 96
    // requested workers without rounding down to 64 bands.
    let tall_source = home.join("tall-128.ppm");
    let tall_rows: Vec<Vec<[u8; 3]>> = (0..128)
        .map(|y| {
            let level = ((y * 2) % 256) as u8;
            vec![[level, level, level]; 16]
        })
        .collect();
    write_ppm_rows(&tall_source, &tall_rows);
    let yolo_output = home.join("yolo-96-workers.ppm");
    let yolo_req = json!({
        "source": tall_source,
        "output": yolo_output,
        "cell_size": 96,
        "angle": 0.0,
        "shape": "circle",
        "mode": "monochrome",
        "dither": "none",
        "workers": 96,
    });
    let yolo_out = bin_cmd(&home)
        .args(["--yolo", "--halftone-print", &yolo_req.to_string()])
        .output()
        .expect("run disc-library --yolo --halftone-print");
    assert!(
        yolo_out.status.success(),
        "YOLO CLI halftone_print failed: stderr={}",
        String::from_utf8_lossy(&yolo_out.stderr)
    );
    let yolo_res: Value = serde_json::from_slice(&yolo_out.stdout).expect("YOLO JSON");
    assert_eq!(yolo_res["halftone"]["cell_size"], json!(96));
    assert_eq!(yolo_res["halftone"]["workers"], json!(96));
    let mut standard_req = yolo_req.clone();
    standard_req["output"] = json!(home.join("standard.ppm"));
    let standard = cli_ok(&home, &standard_req);
    assert_eq!(standard["halftone"]["workers"], 96);
    standard_req["output"] = json!(home.join("standard-rpc.ppm"));
    let served = server.call_ok(standard_req);
    assert_eq!(served["halftone"]["workers"], 96);
    let mut tall_expected = Vec::new();
    for (y, row) in tall_rows.iter().enumerate() {
        tall_expected.extend(reference_row(
            row,
            "circle",
            0.0,
            96.0,
            [0, 0, 0],
            [255, 255, 255],
            y,
        ));
    }
    let (_, _, yolo_written) = read_ppm(&yolo_output);
    assert_eq!(yolo_written, tall_expected);
}

// ---------------------------------------------------------------------------
// High-depth video (16-bit b64a & 10-bit v210) fixture builders & readers
// ---------------------------------------------------------------------------

fn mp4_atom(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

/// Build a valid QuickTime `.mov` carrying raw video frames with the given
/// 4CC (`b"b64a"` or `b"v210"`), BT.709 `colr/nclx`, and exact sample table.
fn build_quicktime_raw_mov(
    width: usize,
    height: usize,
    fourcc: [u8; 4],
    depth_field: u16,
    frames: &[Vec<u8>],
) -> Vec<u8> {
    assert!(!frames.is_empty());
    let count = frames.len() as u32;
    let frame_dur = 40u32;
    let total_dur = frame_dur * count;
    let ftyp = mp4_atom(b"ftyp", b"qt  \x00\x00\x02\x00qt  ");
    let mdat_data_start = (ftyp.len() + 8) as u32;
    let mut mdat_body = Vec::new();
    let mut offsets = Vec::with_capacity(frames.len());
    for frame in frames {
        offsets.push(mdat_data_start + mdat_body.len() as u32);
        mdat_body.extend_from_slice(frame);
    }
    let mdat = mp4_atom(b"mdat", &mdat_body);

    let mut mvhd = vec![0u8; 100];
    mvhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd[16..20].copy_from_slice(&total_dur.to_be_bytes());
    mvhd[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd = vec![0u8; 84];
    tkhd[3] = 3;
    tkhd[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd[20..24].copy_from_slice(&total_dur.to_be_bytes());
    tkhd[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd = vec![0u8; 24];
    mdhd[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd[16..20].copy_from_slice(&total_dur.to_be_bytes());

    let mut hdlr = vec![0u8; 25];
    hdlr[8..12].copy_from_slice(b"vide");

    let mut entry = vec![0u8; 78];
    entry[6..8].copy_from_slice(&1u16.to_be_bytes());
    entry[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    entry[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    entry[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    entry[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    entry[40..42].copy_from_slice(&1u16.to_be_bytes());
    entry[74..76].copy_from_slice(&depth_field.to_be_bytes());
    entry[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    // BT.709 limited-range nclx colr box.
    let mut colr = Vec::with_capacity(11);
    colr.extend_from_slice(b"nclx");
    colr.extend_from_slice(&1u16.to_be_bytes()); // BT.709 primaries
    colr.extend_from_slice(&1u16.to_be_bytes()); // BT.709 transfer
    colr.extend_from_slice(&1u16.to_be_bytes()); // BT.709 matrix
    colr.push(0x00); // video range
    entry.extend(mp4_atom(b"colr", &colr));

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_atom(&fourcc, &entry));

    let mut stts = vec![0u8; 16];
    stts[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts[8..12].copy_from_slice(&count.to_be_bytes());
    stts[12..16].copy_from_slice(&frame_dur.to_be_bytes());

    let mut stsc = vec![0u8; 20];
    stsc[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc[12..16].copy_from_slice(&1u32.to_be_bytes());
    stsc[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz = vec![0u8; 12];
    stsz[8..12].copy_from_slice(&count.to_be_bytes());
    for frame in frames {
        stsz.extend_from_slice(&(frame.len() as u32).to_be_bytes());
    }

    let mut stco = vec![0u8; 8];
    stco[4..8].copy_from_slice(&count.to_be_bytes());
    for off in offsets {
        stco.extend_from_slice(&off.to_be_bytes());
    }

    let mut stss = vec![0u8; 8];
    stss[4..8].copy_from_slice(&count.to_be_bytes());
    for idx in 1..=count {
        stss.extend_from_slice(&idx.to_be_bytes());
    }

    let mut stbl = Vec::new();
    stbl.extend(mp4_atom(b"stsd", &stsd));
    stbl.extend(mp4_atom(b"stts", &stts));
    stbl.extend(mp4_atom(b"stsc", &stsc));
    stbl.extend(mp4_atom(b"stsz", &stsz));
    stbl.extend(mp4_atom(b"stco", &stco));
    stbl.extend(mp4_atom(b"stss", &stss));

    let mut minf = Vec::new();
    minf.extend(mp4_atom(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf.extend(mp4_atom(b"stbl", &stbl));

    let mut mdia = Vec::new();
    mdia.extend(mp4_atom(b"mdhd", &mdhd));
    mdia.extend(mp4_atom(b"hdlr", &hdlr));
    mdia.extend(mp4_atom(b"minf", &minf));

    let mut trak = Vec::new();
    trak.extend(mp4_atom(b"tkhd", &tkhd));
    trak.extend(mp4_atom(b"mdia", &mdia));

    let mut moov = Vec::new();
    moov.extend(mp4_atom(b"mvhd", &mvhd));
    moov.extend(mp4_atom(b"trak", &trak));

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_atom(b"moov", &moov));
    out
}

fn pack_b64a_frame(pixels: &[[u16; 4]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len() * 8);
    for &[r, g, b, a] in pixels {
        out.extend_from_slice(&a.to_be_bytes());
        out.extend_from_slice(&r.to_be_bytes());
        out.extend_from_slice(&g.to_be_bytes());
        out.extend_from_slice(&b.to_be_bytes());
    }
    out
}

fn unpack_b64a_frame(data: &[u8]) -> Vec<[u16; 4]> {
    data.chunks_exact(8)
        .map(|px| {
            let a = u16::from_be_bytes([px[0], px[1]]);
            let r = u16::from_be_bytes([px[2], px[3]]);
            let g = u16::from_be_bytes([px[4], px[5]]);
            let b = u16::from_be_bytes([px[6], px[7]]);
            [r, g, b, a]
        })
        .collect()
}

/// Pack a 10-bit 4:2:2 YCbCr frame into QuickTime `v210` format.
fn pack_v210_frame(width: usize, height: usize, y: &[u16], cb: &[u16], cr: &[u16]) -> Vec<u8> {
    assert_eq!(width % 2, 0);
    let cw = width / 2;
    let row_bytes = width.div_ceil(48) * 128;
    let groups = width.div_ceil(6);
    let mut out = vec![0u8; row_bytes * height];
    for row in 0..height {
        let y_row = &y[row * width..(row + 1) * width];
        let cb_row = &cb[row * cw..(row + 1) * cw];
        let cr_row = &cr[row * cw..(row + 1) * cw];
        let dst = &mut out[row * row_bytes..(row + 1) * row_bytes];
        for g in 0..groups {
            let x = g * 6;
            let cx = g * 3;
            let ya = |i: usize| u32::from(y_row[i.min(width - 1)] & 0x3FF);
            let cba = |i: usize| u32::from(cb_row[i.min(cw - 1)] & 0x3FF);
            let cra = |i: usize| u32::from(cr_row[i.min(cw - 1)] & 0x3FF);
            let w0 = cba(cx) | (ya(x) << 10) | (cra(cx) << 20);
            let w1 = ya(x + 1) | (cba(cx + 1) << 10) | (ya(x + 2) << 20);
            let w2 = cra(cx + 1) | (ya(x + 3) << 10) | (cba(cx + 2) << 20);
            let w3 = ya(x + 4) | (cra(cx + 2) << 10) | (ya(x + 5) << 20);
            let off = g * 16;
            dst[off..off + 4].copy_from_slice(&w0.to_le_bytes());
            dst[off + 4..off + 8].copy_from_slice(&w1.to_le_bytes());
            dst[off + 8..off + 12].copy_from_slice(&w2.to_le_bytes());
            dst[off + 12..off + 16].copy_from_slice(&w3.to_le_bytes());
        }
    }
    out
}

/// Extract the video sample entry FourCC, optional `hvcC` payload, and raw
/// video sample byte slices from an ISOBMFF/QuickTime container.
fn inspect_isobmff_video_samples(bytes: &[u8]) -> ([u8; 4], Option<Vec<u8>>, Vec<Vec<u8>>) {
    fn find_box<'a>(data: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
        let mut pos = 0usize;
        while pos + 8 <= data.len() {
            let size = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]])
                as usize;
            if size < 8 || pos + size > data.len() {
                break;
            }
            if &data[pos + 4..pos + 8] == tag {
                return Some(&data[pos + 8..pos + size]);
            }
            pos += size;
        }
        None
    }
    let moov = find_box(bytes, b"moov").expect("moov");
    let trak = find_box(moov, b"trak").expect("trak");
    let mdia = find_box(trak, b"mdia").expect("mdia");
    let minf = find_box(mdia, b"minf").expect("minf");
    let stbl = find_box(minf, b"stbl").expect("stbl");
    let stsd = find_box(stbl, b"stsd").expect("stsd");
    let entry_size = u32::from_be_bytes([stsd[8], stsd[9], stsd[10], stsd[11]]) as usize;
    let fourcc = [stsd[12], stsd[13], stsd[14], stsd[15]];
    let entry_body = &stsd[16..8 + entry_size];
    let hvcc = if entry_body.len() > 78 {
        find_box(&entry_body[78..], b"hvcC").map(|s| s.to_vec())
    } else {
        None
    };
    let stsz = find_box(stbl, b"stsz").expect("stsz");
    let uniform = u32::from_be_bytes([stsz[4], stsz[5], stsz[6], stsz[7]]) as usize;
    let count = u32::from_be_bytes([stsz[8], stsz[9], stsz[10], stsz[11]]) as usize;
    let mut sizes = Vec::with_capacity(count);
    for i in 0..count {
        if uniform != 0 {
            sizes.push(uniform);
        } else {
            let o = 12 + i * 4;
            sizes.push(
                u32::from_be_bytes([stsz[o], stsz[o + 1], stsz[o + 2], stsz[o + 3]]) as usize,
            );
        }
    }
    let mut chunk_offsets = Vec::new();
    if let Some(stco) = find_box(stbl, b"stco") {
        let n = u32::from_be_bytes([stco[4], stco[5], stco[6], stco[7]]) as usize;
        for i in 0..n {
            let o = 8 + i * 4;
            chunk_offsets.push(
                u32::from_be_bytes([stco[o], stco[o + 1], stco[o + 2], stco[o + 3]]) as usize,
            );
        }
    } else if let Some(co64) = find_box(stbl, b"co64") {
        let n = u32::from_be_bytes([co64[4], co64[5], co64[6], co64[7]]) as usize;
        for i in 0..n {
            let o = 8 + i * 8;
            chunk_offsets.push(u64::from_be_bytes([
                co64[o],
                co64[o + 1],
                co64[o + 2],
                co64[o + 3],
                co64[o + 4],
                co64[o + 5],
                co64[o + 6],
                co64[o + 7],
            ]) as usize);
        }
    }
    let mut samples = Vec::with_capacity(count);
    if chunk_offsets.len() == count {
        for (off, sz) in chunk_offsets.into_iter().zip(sizes) {
            samples.push(bytes[off..off + sz].to_vec());
        }
    } else if let Some(&base) = chunk_offsets.first() {
        let mut cursor = base;
        for sz in sizes {
            samples.push(bytes[cursor..cursor + sz].to_vec());
            cursor += sz;
        }
    }
    (fourcc, hvcc, samples)
}

/// High-depth 16-bit RGBA `b64a` video retains exact 16-bit RGB and verbatim
/// 16-bit straight alpha end-to-end across MOV and MKV outputs (and across
/// CLI and served MCP RPC), with zero 8-bit truncation.
#[test]
fn sixteen_bit_video_preserves_sixteen_bit_precision_and_alpha_end_to_end() {
    let home = ScratchDir::new("video16");
    let width = 16usize;
    let height = 8usize;
    let alpha16: u16 = 40123;
    assert_ne!(alpha16 % 257, 0);

    let mut frame_pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let level: u16 = match y % 4 {
                0 => 0,
                1 => 24000,
                2 => 48000,
                _ => 65535,
            };
            let tweak = ((x as u16) * 173).min(65535 - level);
            frame_pixels.push([level + tweak, level, level, alpha16]);
        }
    }
    let raw_frame = pack_b64a_frame(&frame_pixels);
    let source = home.join("source-16bit.mov");
    fs::write(
        &source,
        build_quicktime_raw_mov(
            width,
            height,
            *b"b64a",
            0x0040,
            &[raw_frame.clone(), raw_frame],
        ),
    )
    .unwrap();

    // 1. Screen 16-bit MOV -> 16-bit MOV with custom ink/paper yielding
    // non-8-bit-quantized 16-bit RGB samples (24769, 10320, 4128) and
    // rotating screen angle per frame (`angle_step = 15.0`).
    let out_mov = home.join("screened-16bit.mov");
    let res_mov = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": out_mov,
            "cell_size": 4,
            "angle": 0.0,
            "angle_step": 15.0,
            "shape": "circle",
            "mode": "monochrome",
            "dither": "none",
            "ink": "#804020",
            "paper": "#c0a080",
        }),
    );
    assert_eq!(res_mov["format"], json!("video"));
    assert_eq!(res_mov["container"], json!("mov"));
    assert_eq!(res_mov["codec"], json!("b64a"));
    assert_eq!(res_mov["bit_depth"], json!(16));
    assert_eq!(res_mov["alpha"], json!(true));
    assert_eq!(res_mov["frames"], json!(2));
    assert_eq!(
        res_mov["halftone"]["pixels"],
        json!((width * height * 2) as u64)
    );

    let mov_bytes = fs::read(&out_mov).expect("read screened 16-bit MOV");
    let (fourcc, _, mov_samples) = inspect_isobmff_video_samples(&mov_bytes);
    assert_eq!(
        &fourcc, b"b64a",
        "16-bit MOV output must carry b64a sample entry"
    );
    assert_eq!(mov_samples.len(), 2);

    let frame0 = unpack_b64a_frame(&mov_samples[0]);
    let frame1 = unpack_b64a_frame(&mov_samples[1]);
    assert_ne!(
        frame0, frame1,
        "angle_step=15 must rotate frame 1 relative to frame 0"
    );

    let mut saw_non_8bit_ink = false;
    for (frame_idx, decoded_frame) in [frame0, frame1].iter().enumerate() {
        let angle = 15.0 * frame_idx as f64;
        for y in 0..height {
            for x in 0..width {
                let idx = y * width + x;
                let expected = reference_monochrome_16(
                    frame_pixels[idx],
                    x,
                    y,
                    "circle",
                    angle,
                    4.0,
                    [0x80, 0x40, 0x20],
                    [0xc0, 0xa0, 0x80],
                );
                let actual = decoded_frame[idx];
                assert_eq!(
                    actual, expected,
                    "16-bit video sample mismatch frame={frame_idx} ({x}, {y})"
                );
                assert_eq!(actual[3], alpha16, "16-bit video alpha must be verbatim");
                if actual[0] == 24769 && actual[1] == 10320 && actual[2] == 4128 {
                    assert_ne!(actual[0] % 257, 0);
                    assert_ne!(actual[1] % 257, 0);
                    assert_ne!(actual[2] % 257, 0);
                    saw_non_8bit_ink = true;
                }
            }
        }
    }
    assert!(
        saw_non_8bit_ink,
        "16-bit video test must verify non-8-bit-quantized 16-bit inked RGB samples"
    );

    // 2. Screen 16-bit MOV -> 16-bit MKV over served MCP RPC and verify round-trip.
    let server = ServeHarness::start(&home);
    let out_mkv = home.join("screened-16bit.mkv");
    let res_mkv = server.call_ok(json!({
        "source": source,
        "output": out_mkv,
        "cell_size": 4,
        "angle": 0.0,
        "angle_step": 15.0,
        "shape": "circle",
        "mode": "monochrome",
        "dither": "none",
        "ink": "#804020",
        "paper": "#c0a080",
    }));
    assert_eq!(res_mkv["container"], json!("mkv"));
    assert_eq!(res_mkv["codec"], json!("b64a"));
    assert_eq!(res_mkv["bit_depth"], json!(16));
    assert_eq!(res_mkv["alpha"], json!(true));
    let mkv_bytes = fs::read(&out_mkv).expect("read screened 16-bit MKV");
    assert_eq!(&mkv_bytes[0..4], &[0x1A, 0x45, 0xDF, 0xA3]);
    assert!(mkv_bytes.windows(14).any(|w| w == b"V_UNCOMPRESSED"));
    assert!(mkv_bytes.windows(4).any(|w| w == b"b64a"));

    // Feed the screened 16-bit MKV back into halftone_print -> MOV to verify
    // MKV 16-bit input also retains 16-bit precision end to end.
    let roundtrip_mov = home.join("roundtrip-16bit.mov");
    let res_rt = server.call_ok(json!({
        "source": out_mkv,
        "output": roundtrip_mov,
        "cell_size": 4,
        "angle": 0.0,
    }));
    assert_eq!(res_rt["bit_depth"], json!(16));
    assert_eq!(res_rt["codec"], json!("b64a"));
    assert_eq!(res_rt["alpha"], json!(true));
    let (_, _, rt_samples) = inspect_isobmff_video_samples(&fs::read(&roundtrip_mov).unwrap());
    let rt_frame0 = unpack_b64a_frame(&rt_samples[0]);
    assert!(
        rt_frame0.iter().all(|px| px[3] == alpha16),
        "16-bit alpha must survive MKV -> MOV round-trip verbatim"
    );

    // 3. Scoped memory refusal on high-depth video leaves no output or stage
    // file and keeps the served RPC server healthy.
    let tight = bin_cmd(&home)
        .args(["--settings-set", "memory_budget.ceiling_bytes=128"])
        .output()
        .unwrap();
    assert!(tight.status.success());
    let refused_out = home.join("refused-16bit.mov");
    let err = server.call_err(json!({
        "source": source,
        "output": refused_out,
        "mode": "cmyk",
        "dither": "error_diffusion",
    }));
    assert!(err.contains("ceiling") || err.contains("Halftone"), "{err}");
    assert!(
        !refused_out.exists(),
        "scoped refusal must not publish output"
    );
    let leftover_stage = fs::read_dir(&*home)
        .unwrap()
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().contains(".halftone-stage-"));
    assert!(
        !leftover_stage,
        "scoped refusal must clean up staged temp files"
    );
}

/// High-depth 10-bit 4:2:2 `v210` video preserves 10-bit precision into MOV
/// (`v210`), MP4 (10-bit lossless HEVC `hvc1`), and MKV (`hvc1` 10-bit) without
/// any 8-bit truncation.
#[test]
fn ten_bit_v210_and_hevc_video_preserve_ten_bit_precision_across_containers() {
    let home = ScratchDir::new("video10");
    let width = 16usize;
    let height = 8usize;
    let mut y_plane = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let v: u16 = if y < 4 {
                64 + ((x as u16) * 23)
            } else {
                513 + ((x as u16) * 25)
            };
            y_plane.push(v.min(940));
        }
    }
    let cb = vec![512u16; (width / 2) * height];
    let cr = vec![512u16; (width / 2) * height];
    let v210_frame = pack_v210_frame(width, height, &y_plane, &cb, &cr);
    let src_v210 = home.join("source-10bit-v210.mov");
    fs::write(
        &src_v210,
        build_quicktime_raw_mov(width, height, *b"v210", 24, &[v210_frame]),
    )
    .unwrap();

    // 1. 10-bit v210 MOV -> 10-bit v210 MOV.
    let out_v210 = home.join("screened-10bit.mov");
    let res_v210 = cli_ok(
        &home,
        &json!({
            "source": src_v210,
            "output": out_v210,
            "cell_size": 4,
            "angle": 30.0,
            "shape": "circle",
            "mode": "monochrome",
        }),
    );
    assert_eq!(res_v210["bit_depth"], json!(10));
    assert_eq!(res_v210["codec"], json!("v210"));
    assert_eq!(res_v210["alpha"], json!(false));
    assert!(res_v210["halftone"]["ink_pixels"].as_u64().unwrap() > 0);
    let (fourcc, _, samples) = inspect_isobmff_video_samples(&fs::read(&out_v210).unwrap());
    assert_eq!(&fourcc, b"v210");
    assert_eq!(samples.len(), 1);

    // 2. 10-bit v210 MOV -> 10-bit HEVC MP4 (`hvc1` with `bitDepthLumaMinus8 == 2`).
    let out_mp4 = home.join("screened-10bit.mp4");
    let res_mp4 = cli_ok(
        &home,
        &json!({
            "source": src_v210,
            "output": out_mp4,
            "cell_size": 4,
            "angle": 30.0,
            "shape": "circle",
            "mode": "monochrome",
        }),
    );
    assert_eq!(res_mp4["container"], json!("mp4"));
    assert_eq!(res_mp4["bit_depth"], json!(10));
    assert_eq!(res_mp4["codec"], json!("hevc_intra"));
    let (mp4_fourcc, hvcc, mp4_samples) =
        inspect_isobmff_video_samples(&fs::read(&out_mp4).unwrap());
    assert_eq!(&mp4_fourcc, b"hvc1");
    assert_eq!(mp4_samples.len(), 1);
    let hvcc = hvcc.expect("10-bit MP4 must carry hvcC box");
    assert!(hvcc.len() >= 19, "hvcC too short: {}", hvcc.len());
    // Byte 17 low 3 bits = bitDepthLumaMinus8 (2 => 10-bit).
    assert_eq!(
        hvcc[17] & 0x07,
        2,
        "hvcC bitDepthLumaMinus8 must be 2 (10-bit)"
    );

    // 3. 10-bit HEVC MP4 -> 10-bit MKV preserves 10-bit depth end to end.
    let out_mkv = home.join("screened-10bit.mkv");
    let res_mkv = cli_ok(
        &home,
        &json!({
            "source": out_mp4,
            "output": out_mkv,
            "cell_size": 4,
            "angle": 45.0,
        }),
    );
    assert_eq!(res_mkv["container"], json!("mkv"));
    assert_eq!(res_mkv["bit_depth"], json!(10));
    assert!(out_mkv.is_file());
}

/// SIMD and accelerator dispatch modes (`auto`, `simd`, `cpu`, `gpu` fallback)
/// produce bit-identical output files over CLI and served MCP RPC, publish
/// truthful measured execution receipts, and refuse unknown accelerators.
#[test]
fn simd_and_accelerator_dispatch_modes_and_fallbacks_work_over_cli_and_rpc() {
    let home = ScratchDir::new("accel");
    let source = home.join("gradient.ppm");
    let rows: Vec<Vec<[u8; 3]>> = (0..16)
        .map(|y| {
            (0..32)
                .map(|x| {
                    let v = (((x * 7 + y * 13) % 256) as u8).clamp(8, 248);
                    [v, 255 - v, ((v as u16 + 64) % 256) as u8]
                })
                .collect()
        })
        .collect();
    write_ppm_rows(&source, &rows);

    let out_cpu = home.join("cpu.ppm");
    let out_simd = home.join("simd.ppm");
    let out_auto = home.join("auto.ppm");
    let out_gpu = home.join("gpu.ppm");

    let base_req = |output: &Path, accel: &str| {
        json!({
            "source": source,
            "output": output,
            "cell_size": 5,
            "angle": 22.5,
            "shape": "diamond",
            "mode": "cmyk",
            "dither": "ordered",
            "workers": 4,
            "accelerator": accel,
        })
    };

    let res_cpu = cli_ok(&home, &base_req(&out_cpu, "cpu"));
    let res_simd = cli_ok(&home, &base_req(&out_simd, "simd"));
    let res_auto = cli_ok(&home, &base_req(&out_auto, "auto"));
    let res_gpu = cli_ok(&home, &base_req(&out_gpu, "gpu"));

    let bytes_cpu = fs::read(&out_cpu).unwrap();
    assert_eq!(bytes_cpu, fs::read(&out_simd).unwrap());
    assert_eq!(bytes_cpu, fs::read(&out_auto).unwrap());
    assert_eq!(bytes_cpu, fs::read(&out_gpu).unwrap());

    assert_eq!(
        res_cpu["halftone"]["execution"]["selected"],
        json!("cpu_scalar")
    );
    assert_eq!(
        res_cpu["halftone"]["execution"]["device_class"],
        json!("cpu")
    );
    assert_eq!(res_cpu["halftone"]["execution"]["workers"], json!(4));

    let simd_selected = res_simd["halftone"]["execution"]["selected"]
        .as_str()
        .expect("selected backend");
    let simd_class = res_simd["halftone"]["execution"]["device_class"]
        .as_str()
        .expect("device_class");
    assert_eq!(
        simd_selected,
        disc_os_ffi::simd_kernels::halftone_vector_backend(true)
    );
    if simd_selected != "cpu_scalar" {
        assert_eq!(simd_class, "cpu_vector");
    }
    assert!(
        res_simd["halftone"]["execution"]["cpu_isa"]
            .as_array()
            .is_some_and(|arr| !arr.is_empty()),
        "execution receipt must report detected cpu_isa"
    );
    assert!(
        res_gpu["halftone"]["execution"]["fallback"]["reason"].is_string(),
        "CMYK GPU request must record truthful fallback reason: {}",
        res_gpu["halftone"]["execution"]
    );

    // Verify served MCP schema publishes `accelerator` enum and executes identically.
    let server = ServeHarness::start(&home);
    let tool = server.tool("halftone_print");
    assert_eq!(
        tool["inputSchema"]["properties"]["accelerator"]["enum"],
        json!(["auto", "gpu", "npu", "simd", "cpu"])
    );
    let out_rpc = home.join("rpc-simd.ppm");
    let res_rpc = server.call_ok(base_req(&out_rpc, "simd"));
    assert_eq!(bytes_cpu, fs::read(&out_rpc).unwrap());
    assert_eq!(
        res_rpc["halftone"]["execution"]["selected"],
        json!(simd_selected)
    );

    // Invalid accelerator is refused cleanly without producing an output file.
    let bad_out = home.join("bad-accel.ppm");
    let err = server.call_err(base_req(&bad_out, "quantum"));
    assert!(err.contains("quantum"), "{err}");
    assert!(!bad_out.exists());
}
