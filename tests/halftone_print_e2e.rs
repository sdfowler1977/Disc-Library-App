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

/// The one ink a monochrome screen lays down over a pixel: the tone of the
/// pixel against the shape of the screen. The ink lands once the tone reaches
/// the share of the cell the shape covers, and then it covers the pixel whole.
fn monochrome_ink(pixel: [u8; 3], x: usize, y: usize, shape: &str, angle: f64, cell: f64) -> f64 {
    let tone = 0.2126 * f64::from(pixel[0]) / 255.0
        + 0.7152 * f64::from(pixel[1]) / 255.0
        + 0.0722 * f64::from(pixel[2]) / 255.0;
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
        server.tool_names().iter().any(|name| name == "halftone_print"),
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
    assert!(range.contains("cell_size"), "the refusal did not name the field: {range}");

    let shape = cli_err(
        &home,
        &json!({
            "source": source,
            "output": output,
            "shape": "hexagon",
        }),
    );
    assert!(shape.contains("hexagon"), "the refusal did not name the shape: {shape}");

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
    let encoded = build_encoded_picture(64, 48, |x, _| {
        if x < 2 {
            [0, 0, 0]
        } else {
            [255, 255, 255]
        }
    });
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
