//! End-to-end coverage of the DLNA/UPnP media server: the served device
//! description and service documents, ContentDirectory browse and search
//! over real SOAP, HTTP media delivery with byte ranges, SSDP discovery of
//! a fake renderer on the local network, playback control, in-house
//! conversion, eventing, and the cross-process operation surface where a
//! separate CLI process discovers, sends, controls and stops the server.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

static SCRATCH_SEQ: AtomicU64 = AtomicU64::new(0);

/// The multicast SSDP port the fake renderer listens on.
const SSDP_PORT: u16 = 1900;

/// Tests that run a fake renderer hold this lock: two of them would fight
/// over the fixed multicast port.
static RENDERER_LOCK: Mutex<()> = Mutex::new(());

/// A fresh folder inside the project `bloat/tmp` scratch area, removed when
/// the guard drops.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("tmp")
            .join("dlna-e2e-scratch")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("the scratch folder is created");
        Scratch(path)
    }

    /// The product home: settings, the device UDN, the renderer registry and
    /// the conversion cache all live under it.
    fn data(&self) -> PathBuf {
        let data = self.0.join("data");
        fs::create_dir_all(&data).expect("the data folder is created");
        data
    }

    /// The library the media server exposes.
    fn library(&self) -> PathBuf {
        let library = self.0.join("library");
        fs::create_dir_all(library.join("movies")).expect("the library is created");
        library
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn command(data: &Path, args: &[&str]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command
        .args(args)
        .env("DISC_LIBRARY_DATA", data)
        .env("LIBVA_DRIVERS_PATH", "/nonexistent");
    command
}

fn run_cli(data: &Path, args: &[&str]) -> std::process::Output {
    command(data, args)
        .output()
        .expect("the product binary runs")
}

fn combined(output: &std::process::Output) -> String {
    format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

fn cli_ok(data: &Path, args: &[&str]) -> Value {
    let output = run_cli(data, args);
    assert!(
        output.status.success(),
        "the command {args:?} succeeds: {}",
        combined(&output)
    );
    let text = String::from_utf8(output.stdout).expect("the answer is UTF-8");
    serde_json::from_str(text.trim())
        .unwrap_or_else(|e| panic!("the command {args:?} answers with JSON: {e}: {text}"))
}

fn settings_set(data: &Path, pair: &str) {
    cli_ok(data, &["--settings-set", pair]);
}

/// One free loopback port, taken and released for the server to bind.
fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a free port is found");
    listener.local_addr().expect("the port is reported").port()
}

/// Wait until the port accepts a connection.
fn wait_for_port(port: u16, budget: Duration) {
    let deadline = Instant::now() + budget;
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return;
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("the port {port} never came up");
}

/// The media server child process: `--dlna start` holds the process alive
/// until a stop reaches it.
struct ServerChild {
    child: Child,
    http_port: u16,
}

impl ServerChild {
    fn start(data: &Path, library: &Path) -> Self {
        let http_port = free_port();
        let ssdp_port = free_port();
        settings_set(data, &format!("dlna.library_root={}", library.display()));
        settings_set(data, &format!("dlna.http_port={http_port}"));
        settings_set(data, &format!("dlna.ssdp_port={ssdp_port}"));
        settings_set(data, "dlna.advertise_interval_seconds=3600");
        let child = command(data, &["--dlna", r#"{"action":"start"}"#])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server child starts");
        wait_for_port(http_port, Duration::from_secs(20));
        ServerChild { child, http_port }
    }

    /// Stop through a separate process and wait for the child to exit.
    fn stop(mut self, data: &Path) {
        let answer = cli_ok(data, &["--dlna", r#"{"action":"stop"}"#]);
        assert_eq!(answer["status"].as_str(), Some("stopped"));
        let deadline = Instant::now() + Duration::from_secs(20);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            thread::sleep(Duration::from_millis(50));
        }
        panic!("the server child never exited after the stop");
    }
}

impl Drop for ServerChild {
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

// ---------------------------------------------------------------------------
// Media fixtures
// ---------------------------------------------------------------------------

/// A bit writer for the H.264 parameter sets and slice data.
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

    fn rbsp_trailing_bits(&mut self) {
        self.write_bit(true);
        self.align_zero();
    }

    /// The bits as an emulation-prevention NAL unit with the given header.
    fn into_nal(mut self, header: u8) -> Vec<u8> {
        self.rbsp_trailing_bits();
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

fn mp4_box(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

/// A genuine CAVLC I_PCM Baseline H.264 MP4: one solid `(y, cb, cr)`
/// `width`x`height` picture per sample, so the product decoder and encoder
/// both work on real NAL data.
fn build_ipcm_h264_mp4(
    width: usize,
    height: usize,
    y_val: u8,
    cb_val: u8,
    cr_val: u8,
    pictures: usize,
) -> Vec<u8> {
    assert_eq!(width % 16, 0);
    assert_eq!(height % 16, 0);
    let mb_w = (width / 16) as u32;
    let mb_h = (height / 16) as u32;

    // SPS NAL (Baseline profile 66, CAVLC).
    let mut sps_bits = BitOut::new();
    sps_bits.write_bits(66, 8);
    sps_bits.write_bits(0xC0, 8);
    sps_bits.write_bits(31, 8);
    sps_bits.write_ue(0);
    sps_bits.write_ue(0);
    sps_bits.write_ue(0);
    sps_bits.write_ue(0);
    sps_bits.write_ue(1);
    sps_bits.write_bit(false);
    sps_bits.write_ue(mb_w - 1);
    sps_bits.write_ue(mb_h - 1);
    sps_bits.write_bit(true); // frame_mbs_only_flag
    sps_bits.write_bit(false);
    sps_bits.write_bit(false);
    sps_bits.write_bit(false); // vui_parameters_present_flag
    let sps = sps_bits.into_nal(0x67);

    // PPS NAL (CAVLC).
    let mut pps_bits = BitOut::new();
    pps_bits.write_ue(0);
    pps_bits.write_ue(0);
    pps_bits.write_bit(false);
    pps_bits.write_bit(false);
    pps_bits.write_ue(0);
    pps_bits.write_ue(0);
    pps_bits.write_ue(0);
    pps_bits.write_bit(false);
    pps_bits.write_bits(0, 2);
    pps_bits.write_se(0);
    pps_bits.write_se(0);
    pps_bits.write_se(0);
    pps_bits.write_bit(false);
    pps_bits.write_bit(false);
    pps_bits.write_bit(false);
    let pps = pps_bits.into_nal(0x68);

    // One IDR slice NAL per picture, exact CAVLC I_PCM macroblocks.
    let luma_mb = [y_val; 256];
    let cb_mb = [cb_val; 64];
    let cr_mb = [cr_val; 64];
    let mut samples = Vec::new();
    for _ in 0..pictures {
        let mut idr_bits = BitOut::new();
        idr_bits.write_ue(0); // first_mb_in_slice
        idr_bits.write_ue(7); // slice_type = I
        idr_bits.write_ue(0); // pic_parameter_set_id
        idr_bits.write_bits(0, 4); // frame_num
        idr_bits.write_ue(0); // idr_pic_id
        idr_bits.write_bits(0, 4); // pic_order_cnt_lsb
        idr_bits.write_bit(false);
        idr_bits.write_bit(false);
        idr_bits.write_se(0); // slice_qp_delta
        for _ in 0..(mb_w * mb_h) {
            idr_bits.write_ue(25); // I_PCM
            idr_bits.align_zero();
            idr_bits.write_raw_bytes(&luma_mb);
            idr_bits.write_raw_bytes(&cb_mb);
            idr_bits.write_raw_bytes(&cr_mb);
        }
        let idr = idr_bits.into_nal(0x65);
        let mut sample = Vec::with_capacity(4 + idr.len());
        sample.extend_from_slice(&(idr.len() as u32).to_be_bytes());
        sample.extend_from_slice(&idr);
        samples.push(sample);
    }

    // The avcC configuration box body.
    let mut avcc = Vec::new();
    avcc.extend_from_slice(&[1, sps[1], sps[2], sps[3], 0xFF, 0xE1]);
    avcc.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&sps);
    avcc.push(1);
    avcc.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    avcc.extend_from_slice(&pps);

    let count = samples.len() as u32;
    let duration = count * 40;
    let ftyp = mp4_box(b"ftyp", b"isom\x00\x00\x02\x00isom");
    let mdat_offset = (ftyp.len() + 8) as u32;
    let mdat = mp4_box(b"mdat", &samples.concat());

    let mut mvhd_body = vec![0u8; 100];
    mvhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mvhd_body[16..20].copy_from_slice(&duration.to_be_bytes());
    mvhd_body[20..24].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[24..26].copy_from_slice(&0x0100u16.to_be_bytes());
    mvhd_body[36..40].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[52..56].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    mvhd_body[68..72].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    mvhd_body[96..100].copy_from_slice(&2u32.to_be_bytes());

    let mut tkhd_body = vec![0u8; 84];
    tkhd_body[3] = 3;
    tkhd_body[12..16].copy_from_slice(&1u32.to_be_bytes());
    tkhd_body[20..24].copy_from_slice(&duration.to_be_bytes());
    tkhd_body[40..44].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[56..60].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    tkhd_body[72..76].copy_from_slice(&0x4000_0000u32.to_be_bytes());
    tkhd_body[76..80].copy_from_slice(&((width as u32) << 16).to_be_bytes());
    tkhd_body[80..84].copy_from_slice(&((height as u32) << 16).to_be_bytes());

    let mut mdhd_body = vec![0u8; 24];
    mdhd_body[12..16].copy_from_slice(&1000u32.to_be_bytes());
    mdhd_body[16..20].copy_from_slice(&duration.to_be_bytes());

    let mut hdlr_body = vec![0u8; 25];
    hdlr_body[8..12].copy_from_slice(b"vide");

    let mut avc1_body = vec![0u8; 78];
    avc1_body[6..8].copy_from_slice(&1u16.to_be_bytes());
    avc1_body[24..26].copy_from_slice(&(width as u16).to_be_bytes());
    avc1_body[26..28].copy_from_slice(&(height as u16).to_be_bytes());
    avc1_body[28..32].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1_body[32..36].copy_from_slice(&0x0048_0000u32.to_be_bytes());
    avc1_body[40..42].copy_from_slice(&1u16.to_be_bytes());
    avc1_body[74..76].copy_from_slice(&24u16.to_be_bytes());
    avc1_body[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    avc1_body.extend(mp4_box(b"avcC", &avcc));

    let mut stsd_body = vec![0u8; 8];
    stsd_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd_body.extend(mp4_box(b"avc1", &avc1_body));

    let mut stts_body = vec![0u8; 16];
    stts_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stts_body[8..12].copy_from_slice(&count.to_be_bytes());
    stts_body[12..16].copy_from_slice(&40u32.to_be_bytes());

    let mut stsc_body = vec![0u8; 20];
    stsc_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[8..12].copy_from_slice(&1u32.to_be_bytes());
    stsc_body[12..16].copy_from_slice(&count.to_be_bytes());
    stsc_body[16..20].copy_from_slice(&1u32.to_be_bytes());

    let mut stsz_body = vec![0u8; 12];
    stsz_body[8..12].copy_from_slice(&count.to_be_bytes());
    for sample in &samples {
        stsz_body.extend_from_slice(&(sample.len() as u32).to_be_bytes());
    }

    let mut stco_body = vec![0u8; 12];
    stco_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stco_body[8..12].copy_from_slice(&mdat_offset.to_be_bytes());

    let mut stss_body = vec![0u8; 12];
    stss_body[4..8].copy_from_slice(&1u32.to_be_bytes());
    stss_body[8..12].copy_from_slice(&count.to_be_bytes());

    let mut stbl_body = Vec::new();
    stbl_body.extend(mp4_box(b"stsd", &stsd_body));
    stbl_body.extend(mp4_box(b"stts", &stts_body));
    stbl_body.extend(mp4_box(b"stsc", &stsc_body));
    stbl_body.extend(mp4_box(b"stsz", &stsz_body));
    stbl_body.extend(mp4_box(b"stco", &stco_body));
    stbl_body.extend(mp4_box(b"stss", &stss_body));

    let mut minf_body = Vec::new();
    minf_body.extend(mp4_box(b"vmhd", &[0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]));
    minf_body.extend(mp4_box(b"stbl", &stbl_body));

    let mut mdia_body = Vec::new();
    mdia_body.extend(mp4_box(b"mdhd", &mdhd_body));
    mdia_body.extend(mp4_box(b"hdlr", &hdlr_body));
    mdia_body.extend(mp4_box(b"minf", &minf_body));

    let mut trak_body = Vec::new();
    trak_body.extend(mp4_box(b"tkhd", &tkhd_body));
    trak_body.extend(mp4_box(b"mdia", &mdia_body));

    let mut moov_body = Vec::new();
    moov_body.extend(mp4_box(b"mvhd", &mvhd_body));
    moov_body.extend(mp4_box(b"trak", &trak_body));

    let mut out = Vec::new();
    out.extend(ftyp);
    out.extend(mdat);
    out.extend(mp4_box(b"moov", &moov_body));
    out
}

/// A half-second 48 kHz mono WAV tone.
fn write_test_wave(path: &Path) {
    let rate = 48_000u32;
    let samples = rate / 2;
    let bytes = samples * 2;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * 2).to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for index in 0..samples {
        let sample = if (index / 100) % 2 == 0 {
            4000i16
        } else {
            -4000i16
        };
        data.extend_from_slice(&sample.to_le_bytes());
    }
    fs::write(path, data).expect("the test wave is written");
}

/// The standard library fixture: two movies, one tone and one ignored file.
fn populate_library(library: &Path) -> (PathBuf, PathBuf, Vec<u8>) {
    let clip = library.join("clip.mp4");
    let clip_bytes = build_ipcm_h264_mp4(320, 176, 16, 128, 128, 3);
    fs::write(&clip, &clip_bytes).expect("the clip is written");
    let second = library.join("movies").join("second.mp4");
    let second_bytes = build_ipcm_h264_mp4(320, 176, 200, 128, 128, 3);
    fs::write(&second, &second_bytes).expect("the second movie is written");
    let tone = library.join("tone.wav");
    write_test_wave(&tone);
    fs::write(library.join("notes.txt"), b"ignored").expect("the note is written");
    (clip, tone, clip_bytes)
}

// ---------------------------------------------------------------------------
// The HTTP client
// ---------------------------------------------------------------------------

struct Reply {
    status: u16,
    headers: String,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> String {
        for line in self.headers.lines() {
            if let Some((key, value)) = line.split_once(':') {
                if key.trim().eq_ignore_ascii_case(name) {
                    return value.trim().to_owned();
                }
            }
        }
        String::new()
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).to_string()
    }
}

fn http(port: u16, method: &str, path: &str, extra: &[(&str, &str)], body: &[u8]) -> Reply {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server is reachable");
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .expect("the read timeout is set");
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n");
    for (name, value) in extra {
        request.push_str(&format!("{name}: {value}\r\n"));
    }
    request.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    stream
        .write_all(request.as_bytes())
        .and_then(|_| stream.write_all(body))
        .and_then(|_| stream.flush())
        .expect("the request is sent");
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).expect("the response arrives");
    let split = raw
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("the response carries a header section");
    let headers = String::from_utf8_lossy(&raw[..split]).to_string();
    let status = headers
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .expect("the status line parses");
    Reply {
        status,
        headers,
        body: raw[split + 4..].to_vec(),
    }
}

fn soap(port: u16, path: &str, service: &str, action: &str, arguments: &str) -> Reply {
    let envelope = format!(
        "<?xml version=\"1.0\"?>\
         <s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\" \
         s:encodingStyle=\"http://schemas.xmlsoap.org/soap/encoding/\">\
         <s:Body><u:{action} xmlns:u=\"{service}\">{arguments}</u:{action}></s:Body>\
         </s:Envelope>"
    );
    http(
        port,
        "POST",
        path,
        &[
            ("Content-Type", "text/xml; charset=\"utf-8\""),
            ("SOAPACTION", &format!("\"{service}#{action}\"")),
        ],
        envelope.as_bytes(),
    )
}

const CONTENT_DIRECTORY: &str = "urn:schemas-upnp-org:service:ContentDirectory:1";

// ---------------------------------------------------------------------------
// The fake renderer
// ---------------------------------------------------------------------------

/// A stand-in renderer: an HTTP service that answers the device description
/// and the two control services, and a UDP socket that listens on the SSDP
/// multicast group and answers M-SEARCH requests.
struct FakeRenderer {
    port: u16,
    multicast: bool,
    received: Arc<Mutex<Vec<String>>>,
    searches: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    http_handle: Option<thread::JoinHandle<()>>,
    ssdp_handle: Option<thread::JoinHandle<()>>,
}

impl FakeRenderer {
    fn start(sinks: &[&str]) -> Self {
        Self::start_with_fault(sinks, None)
    }

    fn start_with_fault(sinks: &[&str], fail_action: Option<&str>) -> Self {
        let port = free_port();
        let received: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let searches: Arc<AtomicUsize> = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let fail_action = fail_action.map(str::to_owned);

        let description = format!(
            "<?xml version=\"1.0\"?>\
             <root xmlns=\"urn:schemas-upnp-org:device-1-0\">\
             <device>\
             <deviceType>urn:schemas-upnp-org:device:MediaRenderer:1</deviceType>\
             <friendlyName>Fake TV</friendlyName>\
             <manufacturer>Example</manufacturer>\
             <modelName>FakeModel</modelName>\
             <UDN>uuid:fake-renderer</UDN>\
             <Sink>{}</Sink>\
             <serviceList>\
             <service>\
             <serviceType>urn:schemas-upnp-org:service:AVTransport:1</serviceType>\
             <serviceId>urn:upnp-org:serviceId:AVTransport</serviceId>\
             <controlURL>/ctl/AVTransport</controlURL>\
             <eventSubURL>/evt/AVTransport</eventSubURL>\
             <SCPDURL>/scpd/AVTransport.xml</SCPDURL>\
             </service>\
             <service>\
             <serviceType>urn:schemas-upnp-org:service:RenderingControl:1</serviceType>\
             <serviceId>urn:upnp-org:serviceId:RenderingControl</serviceId>\
             <controlURL>/ctl/RenderingControl</controlURL>\
             <eventSubURL>/evt/RenderingControl</eventSubURL>\
             <SCPDURL>/scpd/RenderingControl.xml</SCPDURL>\
             </service>\
             </serviceList>\
             </device>\
             </root>",
            sinks.join(",")
        );

        // The HTTP service.
        let listener = TcpListener::bind(("127.0.0.1", port)).expect("the renderer binds");
        listener
            .set_nonblocking(true)
            .expect("the renderer listener is non-blocking");
        let http_handle = {
            let received = Arc::clone(&received);
            let stop = Arc::clone(&stop);
            let description = description.clone();
            let fail_action = fail_action.clone();
            thread::Builder::new()
                .name("fake-renderer-http".into())
                .spawn(move || {
                    while !stop.load(Ordering::Relaxed) {
                        let Ok((mut stream, _)) = listener.accept() else {
                            thread::sleep(Duration::from_millis(20));
                            continue;
                        };
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
                        let mut raw = Vec::new();
                        let mut chunk = [0u8; 4096];
                        loop {
                            match stream.read(&mut chunk) {
                                Ok(0) => break,
                                Ok(read) => {
                                    raw.extend_from_slice(&chunk[..read]);
                                    let headers_done =
                                        raw.windows(4).any(|window| window == b"\r\n\r\n");
                                    if headers_done {
                                        let head = String::from_utf8_lossy(&raw).to_string();
                                        let head_end = head.find("\r\n\r\n").unwrap_or(0);
                                        let length: usize = head
                                            .lines()
                                            .find(|line| {
                                                line.to_ascii_lowercase()
                                                    .starts_with("content-length:")
                                            })
                                            .and_then(|line| line.split(':').nth(1))
                                            .and_then(|value| value.trim().parse().ok())
                                            .unwrap_or(0);
                                        if raw.len() >= head_end + 4 + length {
                                            break;
                                        }
                                    }
                                    if raw.len() > 1024 * 1024 {
                                        break;
                                    }
                                }
                                Err(_) => break,
                            }
                        }
                        serve_fake_request(
                            &mut stream,
                            &raw,
                            &description,
                            &received,
                            fail_action.as_deref(),
                        );
                        let _ = stream.flush();
                    }
                })
                .expect("the renderer http thread spawns")
        };

        // The SSDP multicast listener.
        let (multicast, ssdp_handle) = match UdpSocket::bind(("0.0.0.0", SSDP_PORT)) {
            Ok(socket) => {
                let _ = socket.join_multicast_v4(
                    &std::net::Ipv4Addr::new(239, 255, 255, 250),
                    &std::net::Ipv4Addr::UNSPECIFIED,
                );
                let _ = socket.set_read_timeout(Some(Duration::from_millis(100)));
                let handle = {
                    let searches = Arc::clone(&searches);
                    let stop = Arc::clone(&stop);
                    thread::Builder::new()
                        .name("fake-renderer-ssdp".into())
                        .spawn(move || {
                            let mut buffer = [0u8; 4096];
                            while !stop.load(Ordering::Relaxed) {
                                let Ok((size, from)) = socket.recv_from(&mut buffer) else {
                                    continue;
                                };
                                let text = String::from_utf8_lossy(&buffer[..size]).to_string();
                                if !text.to_ascii_uppercase().starts_with("M-SEARCH") {
                                    continue;
                                }
                                searches.fetch_add(1, Ordering::SeqCst);
                                let target = text
                                    .lines()
                                    .find(|line| line.to_ascii_uppercase().starts_with("ST:"))
                                    .and_then(|line| line.split_once(':').map(|(_, v)| v.trim()))
                                    .unwrap_or("upnp:rootdevice")
                                    .to_owned();
                                let response = format!(
                                    "HTTP/1.1 200 OK\r\n\
                                     CACHE-CONTROL: max-age=1800\r\n\
                                     SERVER: FakeRenderer UPnP/1.0\r\n\
                                     ST: {target}\r\n\
                                     USN: uuid:fake-renderer::{target}\r\n\
                                     LOCATION: http://127.0.0.1:{port}/desc.xml\r\n\r\n"
                                );
                                let _ = socket.send_to(response.as_bytes(), from);
                            }
                        })
                        .expect("the renderer ssdp thread spawns")
                };
                (true, Some(handle))
            }
            Err(_) => (false, None),
        };

        FakeRenderer {
            port,
            multicast,
            received,
            searches,
            stop,
            http_handle: Some(http_handle),
            ssdp_handle,
        }
    }

    fn actions(&self) -> Vec<String> {
        self.received
            .lock()
            .expect("the received log locks")
            .iter()
            .map(|body| {
                // The action element of the SOAP request carries the name
                // right after the `<u:` prefix.
                body.find("<u:").map(|start| {
                    let rest = &body[start + 3..];
                    let end = rest
                        .find(|c: char| c == ' ' || c == '>')
                        .unwrap_or(rest.len());
                    rest[..end].to_owned()
                })
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }
}

impl Drop for FakeRenderer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.http_handle.take() {
            let _ = handle.join();
        }
        if let Some(handle) = self.ssdp_handle.take() {
            let _ = handle.join();
        }
    }
}

/// Answer one request the fake renderer received.
fn serve_fake_request(
    stream: &mut TcpStream,
    raw: &[u8],
    description: &str,
    received: &Mutex<Vec<String>>,
    fail_action: Option<&str>,
) {
    let text = String::from_utf8_lossy(raw).to_string();
    let Some(head_end) = text.find("\r\n\r\n") else {
        return;
    };
    let head = &text[..head_end];
    let body = &text[head_end + 4..];
    let mut lines = head.lines();
    let Some(request_line) = lines.next() else {
        return;
    };
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default();
    let path = parts.next().unwrap_or("/");
    let soap_action = head
        .lines()
        .find(|line| line.to_ascii_uppercase().starts_with("SOAPACTION:"))
        .and_then(|line| {
            line.split_once(':')
                .map(|(_, v)| v.trim().trim_matches('"'))
        })
        .unwrap_or_default()
        .to_owned();
    if method == "GET" && (path == "/desc.xml" || path == "/description.xml") {
        let headers = format!(
            "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
            description.len()
        );
        let _ = write!(stream, "HTTP/1.1 200 OK\r\n{headers}\r\n{description}");
        return;
    }
    if method == "POST" && soap_action.contains('#') {
        if let Ok(mut log) = received.lock() {
            log.push(body.to_owned());
        }
        let action = soap_action.split('#').nth(1).unwrap_or("Action").to_owned();
        if fail_action.is_some_and(|failing| failing == action) {
            let fault = "<?xml version=\"1.0\"?>\
                 <s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\">\
                 <s:Body><s:Fault>\
                 <faultcode>s:Client</faultcode>\
                 <faultstring>UPnPError</faultstring>\
                 <detail><UPnPError xmlns=\"urn:schemas-upnp-org:control-1-0\">\
                 <errorCode>714</errorCode>\
                 <errorDescription>Illegal MIME-type</errorDescription>\
                 </UPnPError></detail>\
                 </s:Fault></s:Body></s:Envelope>";
            let headers = format!(
                "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
                fault.len()
            );
            let _ = write!(
                stream,
                "HTTP/1.1 500 Internal Server Error\r\n{headers}\r\n{fault}"
            );
            return;
        }
        let response = format!(
            "<?xml version=\"1.0\"?>\
             <s:Envelope xmlns:s=\"http://schemas.xmlsoap.org/soap/envelope/\">\
             <s:Body>\
             <u:{action}Response xmlns:u=\"urn:schemas-upnp-org:service:x\">\
             <InstanceID>0</InstanceID>\
             </u:{action}Response>\
             </s:Body></s:Envelope>"
        );
        let headers = format!(
            "Content-Type: text/xml; charset=\"utf-8\"\r\nContent-Length: {}\r\nConnection: close\r\n",
            response.len()
        );
        let _ = write!(stream, "HTTP/1.1 200 OK\r\n{headers}\r\n{response}");
        return;
    }
    let _ = write!(
        stream,
        "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n"
    );
}

/// Write the renderer registry the discovery would have produced, for the
/// rare host where the fixed multicast port is already taken.
fn seed_renderer_registry(data: &Path, renderer: &FakeRenderer) {
    let entry = json!({
        "udn": "uuid:fake-renderer",
        "friendly_name": "Fake TV",
        "manufacturer": "Example",
        "model_name": "FakeModel",
        "description_url": format!("http://127.0.0.1:{}/desc.xml", renderer.port),
        "av_transport_control": format!(
            "http://127.0.0.1:{}/ctl/AVTransport", renderer.port
        ),
        "rendering_control": format!(
            "http://127.0.0.1:{}/ctl/RenderingControl", renderer.port
        ),
        "sink_protocols": ["http-get:*:video/mp4:*"],
    });
    let document = json!([entry]).to_string();
    fs::write(data.join("dlna-renderers.json"), document).expect("the registry is seeded");
}

/// Discover the fake renderer through the product, falling back to the
/// seeded registry when the host holds the multicast port.
fn discover_renderer(data: &Path, renderer: &FakeRenderer) -> Value {
    if renderer.multicast {
        cli_ok(
            data,
            &["--dlna", r#"{"action":"discover","timeout_ms":4000}"#],
        )
    } else {
        seed_renderer_registry(data, renderer);
        cli_ok(data, &["--dlna", r#"{"action":"renderers"}"#])
    }
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[test]
fn the_server_serves_the_upnp_surface_and_the_media() {
    let scratch = Scratch::new("surface");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, clip_bytes) = populate_library(&library);
    let server = ServerChild::start(&data, &library);
    let port = server.http_port;

    // The device description names the device and its services with a valid
    // UUID UDN and no invalid ::ms suffix.
    let description = http(port, "GET", "/description.xml", &[], &[]);
    assert_eq!(description.status, 200);
    let document = description.text();
    assert!(
        document.contains("urn:schemas-upnp-org:device:MediaServer:1"),
        "{document}"
    );
    assert!(document.contains(CONTENT_DIRECTORY), "{document}");
    assert!(document.contains("urn:schemas-upnp-org:service:ConnectionManager:1"));
    assert!(document.contains("/ctl/ContentDirectory"));
    assert!(document.contains("/ctl/ConnectionManager"));
    assert!(
        !document.contains("::ms"),
        "UDN must not use ::ms suffix: {document}"
    );
    let udn_start = document.find("<UDN>").expect("UDN opening tag") + 5;
    let udn_end = udn_start
        + document[udn_start..]
            .find("</UDN>")
            .expect("UDN closing tag");
    let udn = &document[udn_start..udn_end];
    let uuid = udn.strip_prefix("uuid:").expect("uuid: prefix");
    let groups: Vec<usize> = uuid.split('-').map(str::len).collect();
    assert_eq!(groups, vec![8, 4, 4, 4, 12], "invalid UUID UDN: {udn}");

    // The service documents carry every action with required argument
    // directions and resolved state variables.
    let scpd = http(port, "GET", "/scpd/ContentDirectory.xml", &[], &[]);
    assert_eq!(scpd.status, 200);
    let scpd_text = scpd.text();
    assert!(scpd_text.contains("<argumentList>"), "{scpd_text}");
    assert!(
        scpd_text.contains("<direction>in</direction>"),
        "{scpd_text}"
    );
    assert!(
        scpd_text.contains("<direction>out</direction>"),
        "{scpd_text}"
    );
    for action in [
        "GetSearchCapabilities",
        "GetSortCapabilities",
        "GetFeatureList",
        "Browse",
        "Search",
        "GetSystemUpdateID",
        "GetContainerUpdateIDs",
    ] {
        assert!(
            scpd_text.contains(&format!("<action><name>{action}</name>")),
            "the SCPD names {action}"
        );
    }
    for argument in [
        "ObjectID",
        "BrowseFlag",
        "ContainerID",
        "Filter",
        "UpdateID",
    ] {
        assert!(
            scpd_text.contains(&format!("<stateVariable><name>{argument}</name>")),
            "the state table carries {argument}"
        );
        assert!(
            scpd_text.contains(&format!(
                "<relatedStateVariable>{argument}</relatedStateVariable>"
            )),
            "the argument {argument} resolves to its state variable"
        );
    }
    for numeric_var in [
        "Id",
        "UpdateID",
        "StartingIndex",
        "RequestedCount",
        "NumberReturned",
        "TotalMatches",
    ] {
        assert!(
            scpd_text.contains(&format!(
                "<stateVariable><name>{numeric_var}</name><dataType>ui4</dataType></stateVariable>"
            )),
            "ContentDirectory numeric variable {numeric_var} must declare ui4: {scpd_text}"
        );
    }
    let manager = http(port, "GET", "/scpd/ConnectionManager.xml", &[], &[]);
    assert_eq!(manager.status, 200);
    let manager_text = manager.text();
    assert!(manager_text.contains("<argumentList>"), "{manager_text}");
    assert!(
        manager_text.contains("<direction>in</direction>"),
        "{manager_text}"
    );
    assert!(
        manager_text.contains("<direction>out</direction>"),
        "{manager_text}"
    );
    for action in [
        "GetProtocolInfo",
        "PrepareForConnection",
        "ConnectionComplete",
        "GetCurrentConnectionIDs",
        "GetCurrentConnectionInfo",
    ] {
        assert!(
            manager_text.contains(&format!("<action><name>{action}</name>")),
            "ConnectionManager SCPD missing {action}: {manager_text}"
        );
    }
    for numeric_var in ["ConnectionID", "PeerConnectionID", "AVTransportID", "RcsID"] {
        assert!(
            manager_text.contains(&format!(
                "<stateVariable><name>{numeric_var}</name><dataType>i4</dataType></stateVariable>"
            )),
            "ConnectionManager numeric variable {numeric_var} must declare i4: {manager_text}"
        );
    }

    // ContentDirectory required capabilities and feature list actions over SOAP.
    let sort_caps = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "GetSortCapabilities",
        "",
    );
    assert_eq!(sort_caps.status, 200, "{}", sort_caps.text());
    assert!(
        sort_caps
            .text()
            .contains("<SortCaps>dc:title,upnp:class</SortCaps>"),
        "{}",
        sort_caps.text()
    );

    let feature_list = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "GetFeatureList",
        "",
    );
    assert_eq!(feature_list.status, 200, "{}", feature_list.text());
    assert!(
        feature_list.text().contains("<FeatureList>")
            && feature_list.text().contains("urn:schemas-upnp-org:av:avs"),
        "{}",
        feature_list.text()
    );

    // Real SOAP pagination and sorting on BrowseDirectChildren.
    let paged_browse = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "Browse",
        "<ObjectID>0</ObjectID><BrowseFlag>BrowseDirectChildren</BrowseFlag>\
         <StartingIndex>1</StartingIndex><RequestedCount>1</RequestedCount>\
         <SortCriteria>-dc:title</SortCriteria>",
    );
    assert_eq!(paged_browse.status, 200, "{}", paged_browse.text());
    let paged_text = paged_browse.text();
    assert!(
        paged_text.contains("<NumberReturned>1</NumberReturned>"),
        "{paged_text}"
    );
    assert!(
        paged_text.contains("<TotalMatches>3</TotalMatches>"),
        "{paged_text}"
    );
    assert!(
        paged_text.contains(">movies<"),
        "middle item in descending order is movies: {paged_text}"
    );

    // ConnectionManager real connection tracking across multiple SOAP requests.
    const CONNECTION_MANAGER: &str = "urn:schemas-upnp-org:service:ConnectionManager:1";
    let empty_ids = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "GetCurrentConnectionIDs",
        "",
    );
    assert_eq!(empty_ids.status, 200, "{}", empty_ids.text());
    assert!(
        empty_ids.text().contains("<ConnectionIDs></ConnectionIDs>"),
        "{}",
        empty_ids.text()
    );

    let missing_info = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "GetCurrentConnectionInfo",
        "<ConnectionID>0</ConnectionID>",
    );
    assert_eq!(missing_info.status, 500, "{}", missing_info.text());
    assert!(
        missing_info.text().contains("<errorCode>706</errorCode>"),
        "{}",
        missing_info.text()
    );

    let prep1 = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "PrepareForConnection",
        "<RemoteProtocolInfo>http-get:*:video/mp4:*</RemoteProtocolInfo>\
         <PeerConnectionManager>uuid:renderer-a/CM</PeerConnectionManager>\
         <PeerConnectionID>11</PeerConnectionID>\
         <Direction>Output</Direction>",
    );
    assert_eq!(prep1.status, 200, "{}", prep1.text());
    assert!(
        prep1.text().contains("<ConnectionID>1</ConnectionID>"),
        "{}",
        prep1.text()
    );
    assert!(
        prep1.text().contains("<AVTransportID>-1</AVTransportID>"),
        "{}",
        prep1.text()
    );
    assert!(
        prep1.text().contains("<RcsID>-1</RcsID>"),
        "{}",
        prep1.text()
    );

    let prep2 = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "PrepareForConnection",
        "<RemoteProtocolInfo>http-get:*:audio/L16:*</RemoteProtocolInfo>\
         <PeerConnectionManager>uuid:renderer-b/CM</PeerConnectionManager>\
         <PeerConnectionID>22</PeerConnectionID>\
         <Direction>Input</Direction>",
    );
    assert_eq!(prep2.status, 200, "{}", prep2.text());
    assert!(
        prep2.text().contains("<ConnectionID>2</ConnectionID>"),
        "{}",
        prep2.text()
    );

    let active_ids = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "GetCurrentConnectionIDs",
        "",
    );
    assert_eq!(active_ids.status, 200, "{}", active_ids.text());
    assert!(
        active_ids
            .text()
            .contains("<ConnectionIDs>1,2</ConnectionIDs>"),
        "{}",
        active_ids.text()
    );

    let info1 = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "GetCurrentConnectionInfo",
        "<ConnectionID>1</ConnectionID>",
    );
    assert_eq!(info1.status, 200, "{}", info1.text());
    let info1_text = info1.text();
    assert!(
        info1_text.contains("<ProtocolInfo>http-get:*:video/mp4:*</ProtocolInfo>"),
        "{info1_text}"
    );
    assert!(
        info1_text.contains("<PeerConnectionManager>uuid:renderer-a/CM</PeerConnectionManager>"),
        "{info1_text}"
    );
    assert!(
        info1_text.contains("<PeerConnectionID>11</PeerConnectionID>"),
        "{info1_text}"
    );
    assert!(
        info1_text.contains("<Direction>Output</Direction>"),
        "{info1_text}"
    );
    assert!(info1_text.contains("<Status>OK</Status>"), "{info1_text}");

    let complete1 = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "ConnectionComplete",
        "<ConnectionID>1</ConnectionID>",
    );
    assert_eq!(complete1.status, 200, "{}", complete1.text());

    let after_complete_ids = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "GetCurrentConnectionIDs",
        "",
    );
    assert_eq!(
        after_complete_ids.status,
        200,
        "{}",
        after_complete_ids.text()
    );
    assert!(
        after_complete_ids
            .text()
            .contains("<ConnectionIDs>2</ConnectionIDs>"),
        "{}",
        after_complete_ids.text()
    );

    let gone_info = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "GetCurrentConnectionInfo",
        "<ConnectionID>1</ConnectionID>",
    );
    assert_eq!(gone_info.status, 500, "{}", gone_info.text());
    assert!(
        gone_info.text().contains("<errorCode>706</errorCode>"),
        "{}",
        gone_info.text()
    );

    let prep3 = soap(
        port,
        "/ctl/ConnectionManager",
        CONNECTION_MANAGER,
        "PrepareForConnection",
        "<RemoteProtocolInfo>http-get:*:video/mp4:*</RemoteProtocolInfo>\
         <PeerConnectionManager>uuid:renderer-c/CM</PeerConnectionManager>\
         <PeerConnectionID>-1</PeerConnectionID>\
         <Direction>Output</Direction>",
    );
    assert_eq!(prep3.status, 200, "{}", prep3.text());
    assert!(
        prep3.text().contains("<ConnectionID>3</ConnectionID>"),
        "{}",
        prep3.text()
    );

    // BrowseMetadata for root returns the root container, not its children.
    let browse_root_meta = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "Browse",
        "<ObjectID>0</ObjectID><BrowseFlag>BrowseMetadata</BrowseFlag>\
         <StartingIndex>0</StartingIndex><RequestedCount>0</RequestedCount>",
    );
    assert_eq!(browse_root_meta.status, 200);
    let root_meta_text = browse_root_meta.text();
    assert!(
        root_meta_text.contains("<container id=\"0\""),
        "{root_meta_text}"
    );
    assert!(
        root_meta_text.contains("<NumberReturned>1</NumberReturned>"),
        "{root_meta_text}"
    );
    assert!(
        root_meta_text.contains("<TotalMatches>1</TotalMatches>"),
        "{root_meta_text}"
    );
    assert!(
        !root_meta_text.contains("<item id="),
        "BrowseMetadata on root must not return children: {root_meta_text}"
    );

    // Browse the root children over SOAP.
    let browse = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "Browse",
        "<ObjectID>0</ObjectID><BrowseFlag>BrowseDirectChildren</BrowseFlag>\
         <StartingIndex>0</StartingIndex><RequestedCount>0</RequestedCount>",
    );
    assert_eq!(browse.status, 200);
    let browse_text = browse.text();
    assert!(browse_text.contains("DIDL-Lite"), "{browse_text}");
    assert!(browse_text.contains("clip"), "{browse_text}");
    assert!(browse_text.contains("movies"), "{browse_text}");
    assert!(browse_text.contains("tone"), "{browse_text}");
    assert!(
        browse_text.contains("<NumberReturned>3</NumberReturned>"),
        "{browse_text}"
    );

    // Search reaches every depth of the subtree.
    let search = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "Search",
        "<ContainerID>0</ContainerID><Filter>dc:title contains \"second\"</Filter>\
         <StartingIndex>0</StartingIndex><RequestedCount>0</RequestedCount>",
    );
    assert_eq!(search.status, 200);
    let search_text = search.text();
    assert!(
        search_text.contains("<NumberReturned>1</NumberReturned>"),
        "{search_text}"
    );
    assert!(search_text.contains("second"), "{search_text}");

    // An unknown browse flag is a SOAP fault, not a raw error string.
    let fault = soap(
        port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "Browse",
        "<ObjectID>0</ObjectID><BrowseFlag>BrowseSideways</BrowseFlag>",
    );
    assert_eq!(fault.status, 500);
    assert!(
        fault.text().contains("<errorCode>402</errorCode>"),
        "{}",
        fault.text()
    );
    assert!(fault.text().contains("Invalid BrowseFlag"));

    // The full item and its byte ranges.
    let full = http(port, "GET", "/content/1", &[], &[]);
    assert_eq!(full.status, 200);
    assert_eq!(full.header("accept-ranges"), "bytes");
    assert_eq!(full.body, clip_bytes);
    assert_eq!(
        full.header("content-length").parse::<usize>(),
        Ok(clip_bytes.len())
    );

    let ranged = http(port, "GET", "/content/1", &[("Range", "bytes=0-9")], &[]);
    assert_eq!(ranged.status, 206);
    assert_eq!(
        ranged.header("content-range"),
        format!("bytes 0-9/{}", clip_bytes.len())
    );
    assert_eq!(ranged.body, clip_bytes[..10]);

    let suffix = http(port, "GET", "/content/1", &[("Range", "bytes=-5")], &[]);
    assert_eq!(suffix.status, 206);
    let total = clip_bytes.len();
    assert_eq!(
        suffix.header("content-range"),
        format!("bytes {}-{}/{}", total - 5, total - 1, total)
    );
    assert_eq!(suffix.body, clip_bytes[total - 5..]);

    let unsatisfiable = http(
        port,
        "GET",
        "/content/1",
        &[("Range", "bytes=999999-")],
        &[],
    );
    assert_eq!(unsatisfiable.status, 416);

    // A reversed byte range returns a scoped 416 without panicking or dropping the server.
    let reversed = http(port, "GET", "/content/1", &[("Range", "bytes=10-5")], &[]);
    assert_eq!(reversed.status, 416);
    assert_eq!(
        reversed.header("content-range"),
        format!("bytes */{}", clip_bytes.len())
    );

    let head = http(port, "HEAD", "/content/1", &[], &[]);
    assert_eq!(head.status, 200);
    assert_eq!(
        head.header("content-length").parse::<usize>(),
        Ok(clip_bytes.len())
    );
    assert!(head.body.is_empty());

    let missing = http(port, "GET", "/content/99", &[], &[]);
    assert_eq!(missing.status, 404);

    // Eventing: subscribe, unsubscribe and a GETEVENT report.
    let subscribe = http(
        port,
        "POST",
        "/evt/ContentDirectory",
        &[
            ("CALLBACK", "<http://127.0.0.1:9/notify>"),
            ("NT", "upnp:event"),
        ],
        &[],
    );
    assert_eq!(subscribe.status, 200);
    let sid = subscribe.header("sid");
    assert!(!sid.is_empty(), "the subscription carries an id");
    assert!(subscribe.header("timeout").contains("1800"));
    let unsubscribe = http(port, "POST", "/evt/ContentDirectory", &[("SID", &sid)], &[]);
    assert_eq!(unsubscribe.status, 200);
    let event = http(port, "GET", "/evt/ContentDirectory", &[], &[]);
    assert_eq!(event.status, 200);
    assert!(event.text().contains("<e:propertyset"));

    // A separate process sees the running server.
    let status = cli_ok(&data, &["--dlna", r#"{"action":"status"}"#]);
    assert_eq!(status["status"].as_str(), Some("running_elsewhere"));
    assert_eq!(status["http_port"].as_u64(), Some(port as u64));

    // The CLI browse reports the probed media facts.
    let browsed = cli_ok(&data, &["--dlna", r#"{"action":"browse","object_id":"0"}"#]);
    let objects = browsed["objects"].as_array().expect("the object list");
    assert_eq!(objects.len(), 3);
    let clip_row = &objects[0];
    assert_eq!(clip_row["id"].as_str(), Some("1"));
    assert_eq!(clip_row["title"].as_str(), Some("clip"));
    assert_eq!(clip_row["mime"].as_str(), Some("video/mp4"));
    assert_eq!(clip_row["size"].as_u64(), Some(clip_bytes.len() as u64));
    assert_eq!(clip_row["width"].as_u64(), Some(320));
    assert_eq!(clip_row["height"].as_u64(), Some(176));
    let folder_row = &objects[1];
    assert_eq!(folder_row["container"].as_bool(), Some(true));
    let tone_row = &objects[2];
    assert_eq!(tone_row["mime"].as_str(), Some("audio/L16"));

    server.stop(&data);

    // After the stop, the status reports a stopped server.
    let after = cli_ok(&data, &["--dlna", r#"{"action":"status"}"#]);
    assert_eq!(after["status"].as_str(), Some("stopped"));
}

#[test]
fn discovery_send_and_control_run_across_processes() {
    let _guard = RENDERER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("discovery");
    let data = scratch.data();
    let library = scratch.library();
    let (clip, _tone, clip_bytes) = populate_library(&library);
    let renderer = FakeRenderer::start(&["http-get:*:video/mp4:*", "http-get:*:audio/mpeg:*"]);
    let server = ServerChild::start(&data, &library);
    let port = server.http_port;

    // The renderer is discovered over the local network and kept on disk.
    let found = discover_renderer(&data, &renderer);
    let renderers = found["renderers"].as_array().expect("the renderer list");
    let fake_tv = renderers
        .iter()
        .find(|r| r["friendly_name"].as_str() == Some("Fake TV"))
        .unwrap_or_else(|| panic!("Fake TV not discovered in {found}"));
    let sinks = fake_tv["sink_protocols"]
        .as_array()
        .expect("the sink protocols");
    assert!(
        sinks
            .iter()
            .any(|sink| sink.as_str() == Some("http-get:*:video/mp4:*")),
        "{sinks:?}"
    );
    if renderer.multicast {
        assert!(
            renderer.searches.load(Ordering::SeqCst) >= 1,
            "the renderer saw the multicast search"
        );
    }
    assert!(
        data.join("dlna-renderers.json").is_file(),
        "the registry persists"
    );

    // A separate process sends the library item to the discovered renderer.
    let send_payload = json!({
        "action": "send",
        "renderer": "Fake TV",
        "source": clip.display().to_string(),
    })
    .to_string();
    let sent = cli_ok(&data, &["--dlna", &send_payload]);
    assert_eq!(sent["status"].as_str(), Some("playing"), "{sent}");
    assert_eq!(sent["converted"].as_bool(), Some(false), "{sent}");
    assert!(
        sent["url"]
            .as_str()
            .unwrap_or("")
            .ends_with(&format!("/content/1")),
        "{sent}"
    );
    assert!(
        sent["url"]
            .as_str()
            .unwrap_or("")
            .contains(&format!(":{port}")),
        "{sent}"
    );

    // The renderer received the URI and the play command.
    let actions = renderer.actions();
    assert!(
        actions
            .iter()
            .any(|action| action.starts_with("SetAVTransportURI")),
        "{actions:?}"
    );
    assert!(
        actions.iter().any(|action| action.starts_with("Play")),
        "{actions:?}"
    );
    let received = renderer
        .received
        .lock()
        .expect("the received log locks")
        .join("\n");
    assert!(received.contains(&format!("/content/1")), "{received}");

    // A second send carries the title override into the delivered metadata.
    let renamed_payload = json!({
        "action": "send",
        "renderer": "Fake TV",
        "source": clip.display().to_string(),
        "title": "Override Name",
    })
    .to_string();
    let renamed = cli_ok(&data, &["--dlna", &renamed_payload]);
    assert_eq!(renamed["title"].as_str(), Some("Override Name"));
    let received = renderer
        .received
        .lock()
        .expect("the received log locks")
        .join("\n");
    assert!(received.contains("Override Name"), "{received}");

    // Playback control runs over the same registry.
    let paused = cli_ok(
        &data,
        &[
            "--dlna",
            r#"{"action":"control","renderer":"Fake TV","command":"pause"}"#,
        ],
    );
    assert_eq!(paused["status"].as_str(), Some("ok"));
    let louder = cli_ok(
        &data,
        &[
            "--dlna",
            r#"{"action":"control","renderer":"Fake TV","command":"volume","volume":40}"#,
        ],
    );
    assert_eq!(louder["status"].as_str(), Some("ok"));
    let received = renderer
        .received
        .lock()
        .expect("the received log locks")
        .join("\n");
    assert!(received.contains("u:Pause"), "{received}");
    assert!(
        received.contains("<DesiredVolume>40</DesiredVolume>"),
        "{received}"
    );

    // The delivered item is the library file itself.
    let served = http(port, "GET", "/content/1", &[], &[]);
    assert_eq!(served.status, 200);
    assert_eq!(served.body, clip_bytes);

    server.stop(&data);
}

#[test]
fn conversion_produces_a_file_the_renderer_carries() {
    let _guard = RENDERER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("conversion");
    let data = scratch.data();
    let library = scratch.library();
    let (clip, _tone, clip_bytes) = populate_library(&library);
    // The renderer carries audio only, so the video item needs conversion.
    let renderer = FakeRenderer::start(&["http-get:*:audio/mpeg:*"]);
    // The conversion settings must be on disk before the server starts: the
    // server snapshots the configuration at start, and the cache key is
    // derived from it.
    settings_set(&data, "dlna.transcode_enabled=true");
    settings_set(&data, "dlna.transcode_height=0");
    settings_set(&data, "dlna.transcode_bitrate_kbps=2000");
    let server = ServerChild::start(&data, &library);

    let found = discover_renderer(&data, &renderer);
    assert!(
        found["renderers"].as_array().is_some_and(|list| list
            .iter()
            .any(|r| r["friendly_name"].as_str() == Some("Fake TV"))),
        "Fake TV must be discovered: {found}"
    );

    let send_payload = json!({
        "action": "send",
        "renderer": "Fake TV",
        "source": clip.display().to_string(),
    })
    .to_string();
    let sent = cli_ok(&data, &["--dlna", &send_payload]);
    assert_eq!(sent["status"].as_str(), Some("playing"), "{sent}");
    assert_eq!(sent["converted"].as_bool(), Some(true), "{sent}");

    // The conversion landed in the deterministic cache.
    let cache = data.join("dlna-transcode");
    let entries: Vec<PathBuf> = fs::read_dir(&cache)
        .expect("the conversion cache exists")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.extension().and_then(|e| e.to_str()) == Some("mp4"))
        .collect();
    assert_eq!(entries.len(), 1, "one cached conversion: {entries:?}");
    let converted_bytes = fs::read(&entries[0]).expect("the conversion reads back");
    assert!(!converted_bytes.is_empty());
    assert_ne!(converted_bytes, clip_bytes, "the conversion re-encodes");

    // The server delivers the converted bytes from the cache.
    let served = http(server.http_port, "GET", "/content/1", &[], &[]);
    assert_eq!(served.status, 200);
    assert_eq!(served.header("content-type"), "video/mp4");
    assert_eq!(served.body, converted_bytes);

    // The renderer was told to play the item, and SetAVTransportURI DIDL
    // metadata describes the actual served converted MP4 resource with its URL.
    let actions = renderer.actions();
    assert!(
        actions
            .iter()
            .any(|action| action.starts_with("SetAVTransportURI")),
        "{actions:?}"
    );
    let received = renderer
        .received
        .lock()
        .expect("the received log locks")
        .join("\n");
    assert!(
        received.contains("http-get:*:video/mp4:"),
        "DIDL metadata must advertise served video/mp4 MIME: {received}"
    );
    assert!(
        received.contains(&format!("size=&quot;{}&quot;", converted_bytes.len())),
        "DIDL metadata must carry converted byte size {}: {received}",
        converted_bytes.len()
    );
    assert!(
        received.contains("/content/1&lt;/res&gt;"),
        "DIDL <res> must carry resource URL instead of self-closing: {received}"
    );

    server.stop(&data);
}

#[test]
fn soap_fault_stops_playback_and_reports_error() {
    let _guard = RENDERER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let scratch = Scratch::new("soap-fault");
    let data = scratch.data();
    let library = scratch.library();
    let (clip, _tone, _clip_bytes) = populate_library(&library);
    let renderer =
        FakeRenderer::start_with_fault(&["http-get:*:video/mp4:*"], Some("SetAVTransportURI"));
    let server = ServerChild::start(&data, &library);
    discover_renderer(&data, &renderer);

    let send_payload = json!({
        "action": "send",
        "renderer": "Fake TV",
        "source": clip.display().to_string(),
    })
    .to_string();
    let output = run_cli(&data, &["--dlna", &send_payload]);
    assert!(
        !output.status.success(),
        "SOAP fault must fail send instead of reporting playing: {}",
        combined(&output)
    );
    let text = combined(&output);
    assert!(text.contains("714") || text.contains("500"), "{text}");
    let actions = renderer.actions();
    assert!(
        !actions.iter().any(|action| action == "Play"),
        "send must not call Play after SetAVTransportURI fault: {actions:?}"
    );

    server.stop(&data);
}

#[test]
fn request_body_limit_is_runtime_configurable_and_uncapped_in_yolo() {
    let scratch = Scratch::new("body-limit-e2e");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, _clip_bytes) = populate_library(&library);

    // Standard mode enforces the runtime-configured limit.
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "dlna.max_request_body_bytes=128");
    let server = ServerChild::start(&data, &library);
    let big_reply = soap(
        server.http_port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "GetSystemUpdateID",
        &" ".repeat(256),
    );
    assert_eq!(big_reply.status, 413);
    // Server remains healthy after rejecting an oversized request.
    let healthy = http(server.http_port, "GET", "/description.xml", &[], &[]);
    assert_eq!(healthy.status, 200);
    server.stop(&data);

    // YOLO mode lifts the software request body cap even with the same setting.
    settings_set(&data, "memory_budget.mode=yolo");
    let yolo_server = ServerChild::start(&data, &library);
    let yolo_reply = soap(
        yolo_server.http_port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "GetSystemUpdateID",
        &" ".repeat(256),
    );
    assert_eq!(yolo_reply.status, 200, "{}", yolo_reply.text());
    assert!(
        yolo_reply.text().contains("<Id>1</Id>"),
        "{}",
        yolo_reply.text()
    );
    yolo_server.stop(&data);
}

#[test]
fn mcp_same_process_start_status_and_stop_succeed() {
    let scratch = Scratch::new("mcp-same-process");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, _clip_bytes) = populate_library(&library);
    let http_port = free_port();
    let ssdp_port = free_port();
    settings_set(&data, &format!("dlna.library_root={}", library.display()));
    settings_set(&data, &format!("dlna.http_port={http_port}"));
    settings_set(&data, &format!("dlna.ssdp_port={ssdp_port}"));
    settings_set(&data, "dlna.advertise_interval_seconds=3600");
    // The MCP endpoint is off by default; `--serve` only prints its loopback
    // URL when the registered `daemon.mcp` setting enables it.
    settings_set(&data, "daemon.mcp=true");

    struct ChildGuard(Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let mut serve = ChildGuard(
        command(&data, &["--serve", "0"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("mcp server starts"),
    );
    let mut stdout_reader = BufReader::new(serve.0.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout_reader.read_line(&mut line).expect("mcp url line");
    let _stdout_drain = thread::spawn(move || {
        let mut sink = Vec::new();
        let _ = stdout_reader.read_to_end(&mut sink);
    });
    let mcp_port = line
        .trim()
        .strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.strip_suffix("/mcp"))
        .and_then(|raw| raw.parse::<u16>().ok())
        .expect("valid loopback mcp port");
    let key = fs::read_to_string(data.join("server.key"))
        .expect("server key")
        .trim()
        .to_owned();

    let call_raw = |args: Value| -> (Value, Value) {
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "dlna", "arguments": args}
        })
        .to_string();
        let reply = http(
            mcp_port,
            "POST",
            "/mcp",
            &[
                ("Authorization", &format!("Bearer {key}")),
                ("Content-Type", "application/json"),
            ],
            body.as_bytes(),
        );
        assert_eq!(reply.status, 200, "{}", reply.text());
        let envelope: Value = serde_json::from_slice(&reply.body).expect("mcp json");
        let result = envelope["result"].clone();
        (envelope, result)
    };
    let call = |args: Value| -> Value {
        let (envelope, result) = call_raw(args);
        assert_eq!(result["isError"].as_bool(), Some(false), "{envelope}");
        let text = result["content"][0]["text"]
            .as_str()
            .expect("tool text payload");
        serde_json::from_str(text).expect("tool json payload")
    };

    let started = call(json!({"action": "start"}));
    assert_eq!(started["status"].as_str(), Some("running"), "{started}");
    assert_eq!(
        started["resource_mode"].as_str(),
        Some("standard"),
        "{started}"
    );
    assert!(started["max_connections"].as_u64().is_some(), "{started}");
    let status_running = call(json!({"action": "status"}));
    assert_eq!(
        status_running["status"].as_str(),
        Some("running"),
        "{status_running}"
    );
    // A scoped failure stays local: an unknown renderer is an MCP tool error
    // and the media server keeps running.
    let (envelope, failed) = call_raw(json!({
        "action": "control",
        "renderer": "missing-renderer",
        "command": "play"
    }));
    assert_eq!(failed["isError"].as_bool(), Some(true), "{envelope}");
    let status_after_failure = call(json!({"action": "status"}));
    assert_eq!(
        status_after_failure["status"].as_str(),
        Some("running"),
        "{status_after_failure}"
    );
    let stopped = call(json!({"action": "stop"}));
    assert_eq!(stopped["status"].as_str(), Some("stopped"), "{stopped}");
    let status_stopped = call(json!({"action": "status"}));
    assert_eq!(
        status_stopped["status"].as_str(),
        Some("stopped"),
        "{status_stopped}"
    );
}

/// Send raw request bytes, half-close the write side, and read the status
/// code of the answer (zero when the connection closes without one).
fn raw_status(port: u16, request: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("the server is reachable");
    stream
        .set_read_timeout(Some(Duration::from_secs(30)))
        .expect("the read timeout is set");
    stream
        .write_all(request.as_bytes())
        .expect("the request is sent");
    let _ = stream.shutdown(std::net::Shutdown::Write);
    let mut raw = Vec::new();
    let _ = stream.read_to_end(&mut raw);
    let text = String::from_utf8_lossy(&raw).to_string();
    let status = text
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or(0);
    (status, text)
}

/// A SOAP POST whose declared body is far beyond any host's measured memory
/// (2^62 bytes); only the header section is sent.
fn spoofed_soap_header(port: u16) -> String {
    format!(
        "POST /ctl/ContentDirectory HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\
         Content-Type: text/xml; charset=\"utf-8\"\r\n\
         SOAPACTION: \"{CONTENT_DIRECTORY}#GetSystemUpdateID\"\r\n\
         Content-Length: 4611686018427387904\r\nConnection: close\r\n\r\n"
    )
}

#[test]
fn standard_zero_body_limit_follows_measured_budget_and_only_yolo_is_uncapped() {
    let scratch = Scratch::new("body-measured-e2e");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, _clip_bytes) = populate_library(&library);

    // Standard with the setting at zero: the audit's 2 MiB SOAP body fits
    // the measured Standard budget and is served...
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "dlna.max_request_body_bytes=0");
    let server = ServerChild::start(&data, &library);
    let padded = soap(
        server.http_port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "GetSystemUpdateID",
        &" ".repeat(2 * 1024 * 1024),
    );
    assert_eq!(padded.status, 200, "{}", padded.text());
    assert!(padded.text().contains("<Id>1</Id>"), "{}", padded.text());
    // ...but zero is not uncapped: a body beyond the measured Standard
    // ceiling is refused before any of it is read.
    let (status, text) = raw_status(server.http_port, &spoofed_soap_header(server.http_port));
    assert_eq!(status, 413, "{text}");
    let healthy = http(server.http_port, "GET", "/description.xml", &[], &[]);
    assert_eq!(healthy.status, 200);
    server.stop(&data);

    // Performance is measured as well.
    settings_set(&data, "memory_budget.mode=performance");
    let perf = ServerChild::start(&data, &library);
    let (status, text) = raw_status(perf.http_port, &spoofed_soap_header(perf.http_port));
    assert_eq!(status, 413, "{text}");
    perf.stop(&data);

    // YOLO lifts the software cap: the same declared length is accepted and
    // read until the client stops sending, which is an incomplete request
    // (400), not a budget refusal (413).
    settings_set(&data, "memory_budget.mode=yolo");
    let yolo = ServerChild::start(&data, &library);
    let (status, text) = raw_status(yolo.http_port, &spoofed_soap_header(yolo.http_port));
    assert_eq!(status, 400, "{text}");
    let healthy = http(yolo.http_port, "GET", "/description.xml", &[], &[]);
    assert_eq!(healthy.status, 200);
    yolo.stop(&data);
}

/// Open `count` idle connections the server has admitted: each one is held
/// open without a request, and any connection the server answered at once
/// (a refusal) is replaced until all of them are silent.
fn hold_admitted(port: u16, count: usize) -> Vec<TcpStream> {
    let deadline = Instant::now() + Duration::from_secs(20);
    let mut held: Vec<TcpStream> = Vec::new();
    loop {
        while held.len() < count {
            held.push(TcpStream::connect(("127.0.0.1", port)).expect("connect"));
        }
        thread::sleep(Duration::from_millis(300));
        held.retain(|stream| {
            stream
                .set_nonblocking(true)
                .expect("the probe switches to non-blocking");
            let mut probe = [0u8; 1];
            let mut peek = stream;
            let silent = matches!(
                peek.read(&mut probe),
                Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock
            );
            let _ = stream.set_nonblocking(false);
            silent
        });
        if held.len() == count {
            return held;
        }
        assert!(
            Instant::now() < deadline,
            "the server never admitted {count} connections"
        );
    }
}

#[test]
fn standard_connection_budget_is_enforced_on_the_running_server_and_yolo_lifts_it() {
    let scratch = Scratch::new("connection-budget-e2e");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, clip_bytes) = populate_library(&library);

    // Standard with a runtime-configured budget of two connection workers
    // (held within the measured one-per-core budget on a single-core host).
    let slots = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(2);
    settings_set(&data, "memory_budget.mode=standard");
    settings_set(&data, "dlna.max_connections=2");
    let server = ServerChild::start(&data, &library);
    let held = hold_admitted(server.http_port, slots);
    let (status, text) = raw_status(server.http_port, "GET /description.xml HTTP/1.1\r\n\r\n");
    assert_eq!(status, 503, "{text}");
    assert!(text.contains("Retry-After: 1"), "{text}");
    assert!(text.contains("connection budget exhausted"), "{text}");
    // The refusal is scoped: once the held workers finish, the same server
    // serves the real media with byte ranges again.
    drop(held);
    let deadline = Instant::now() + Duration::from_secs(20);
    let ranged = loop {
        let (status, _) = raw_status(server.http_port, "HEAD /content/1 HTTP/1.1\r\n\r\n");
        if status == 200 {
            break http(
                server.http_port,
                "GET",
                "/content/1",
                &[("Range", "bytes=0-9")],
                &[],
            );
        }
        assert!(
            Instant::now() < deadline,
            "the server never released its slots"
        );
        thread::sleep(Duration::from_millis(100));
    };
    assert_eq!(ranged.status, 206);
    assert_eq!(ranged.body, clip_bytes[..10]);
    server.stop(&data);

    // YOLO lifts the connection cap even with the same setting.
    settings_set(&data, "memory_budget.mode=yolo");
    let yolo = ServerChild::start(&data, &library);
    let held = hold_admitted(yolo.http_port, 4);
    let full = http(yolo.http_port, "GET", "/content/1", &[], &[]);
    assert_eq!(full.status, 200);
    assert_eq!(full.body, clip_bytes);
    drop(held);
    yolo.stop(&data);
}

#[test]
fn ssdp_bind_failure_is_reported_in_cli_start_and_cross_process_status_while_http_keeps_serving() {
    let scratch = Scratch::new("ssdp-bind-conflict-cli");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, clip_bytes) = populate_library(&library);

    // Hold the configured SSDP UDP port so the server's SSDP bind must fail.
    let occupied = UdpSocket::bind("0.0.0.0:0").expect("occupy UDP port");
    occupied
        .set_read_timeout(Some(Duration::from_millis(150)))
        .expect("read timeout");
    let ssdp_port = occupied.local_addr().expect("local addr").port();
    let http_port = free_port();

    settings_set(&data, &format!("dlna.library_root={}", library.display()));
    settings_set(&data, &format!("dlna.http_port={http_port}"));
    settings_set(&data, &format!("dlna.ssdp_port={ssdp_port}"));
    settings_set(&data, "dlna.advertise_interval_seconds=3600");

    struct ChildGuard(Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if self.0.try_wait().ok().flatten().is_none() {
                let _ = self.0.kill();
                let _ = self.0.wait();
            }
        }
    }

    let mut child = ChildGuard(
        command(&data, &["--dlna", r#"{"action":"start"}"#])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("the server child starts"),
    );

    // The CLI emits the start result immediately without waiting for stop,
    // reporting degraded status and the exact SSDP bind error.
    let mut stdout_reader = BufReader::new(child.0.stdout.take().expect("stdout"));
    let mut first_line = String::new();
    stdout_reader
        .read_line(&mut first_line)
        .expect("read immediate start JSON line");
    let started: Value = serde_json::from_str(first_line.trim())
        .unwrap_or_else(|e| panic!("start stdout is JSON: {e}: {first_line:?}"));
    assert_eq!(started["status"].as_str(), Some("degraded"), "{started}");
    assert_eq!(started["degraded"].as_bool(), Some(true), "{started}");
    assert_eq!(
        started["http_status"].as_str(),
        Some("running"),
        "{started}"
    );
    assert_eq!(started["ssdp_status"].as_str(), Some("failed"), "{started}");
    assert_eq!(started["ssdp_bound"].as_bool(), Some(false), "{started}");
    assert_eq!(
        started["discovery_available"].as_bool(),
        Some(false),
        "{started}"
    );
    assert_eq!(
        started["http_port"].as_u64(),
        Some(http_port as u64),
        "{started}"
    );
    assert_eq!(
        started["ssdp_port"].as_u64(),
        Some(ssdp_port as u64),
        "{started}"
    );
    let ssdp_error = started["ssdp_error"]
        .as_str()
        .expect("start result carries ssdp_error");
    assert!(
        ssdp_error.contains(&ssdp_port.to_string()),
        "ssdp_error must name port {ssdp_port}: {ssdp_error}"
    );
    assert!(
        started["warnings"]
            .as_array()
            .is_some_and(|w| w.iter().any(|v| v.as_str() == Some(ssdp_error))),
        "{started}"
    );

    // A separate CLI process sees the exact degraded state and SSDP error.
    let status = cli_ok(&data, &["--dlna", r#"{"action":"status"}"#]);
    assert_eq!(
        status["status"].as_str(),
        Some("degraded_elsewhere"),
        "{status}"
    );
    assert_eq!(status["degraded"].as_bool(), Some(true), "{status}");
    assert_eq!(status["http_status"].as_str(), Some("running"), "{status}");
    assert_eq!(status["ssdp_status"].as_str(), Some("failed"), "{status}");
    assert_eq!(status["ssdp_bound"].as_bool(), Some(false), "{status}");
    assert_eq!(
        status["discovery_available"].as_bool(),
        Some(false),
        "{status}"
    );
    assert_eq!(
        status["ssdp_port"].as_u64(),
        Some(ssdp_port as u64),
        "{status}"
    );
    assert_eq!(status["ssdp_error"].as_str(), Some(ssdp_error), "{status}");

    // Failure stays scoped to discovery: HTTP description, SOAP browse, real
    // media delivery with byte ranges, CLI browse, and unrelated workflows keep working.
    let desc = http(http_port, "GET", "/description.xml", &[], &[]);
    assert_eq!(desc.status, 200);
    let browse_soap = soap(
        http_port,
        "/ctl/ContentDirectory",
        CONTENT_DIRECTORY,
        "Browse",
        "<ObjectID>0</ObjectID><BrowseFlag>BrowseDirectChildren</BrowseFlag>\
         <StartingIndex>0</StartingIndex><RequestedCount>0</RequestedCount>",
    );
    assert_eq!(browse_soap.status, 200);
    assert!(
        browse_soap.text().contains("clip"),
        "{}",
        browse_soap.text()
    );

    let ranged = http(
        http_port,
        "GET",
        "/content/1",
        &[("Range", "bytes=0-15")],
        &[],
    );
    assert_eq!(ranged.status, 206);
    assert_eq!(ranged.body, clip_bytes[..16]);

    let full = http(http_port, "GET", "/content/1", &[], &[]);
    assert_eq!(full.status, 200);
    assert_eq!(full.body, clip_bytes);

    let cli_browse = cli_ok(&data, &["--dlna", r#"{"action":"browse","object_id":"0"}"#]);
    assert_eq!(cli_browse["count"].as_u64(), Some(3), "{cli_browse}");

    let settings = cli_ok(&data, &["--settings-describe"]);
    assert!(settings.is_object() || settings.is_array(), "{settings}");

    // Stop cleanly and confirm stderr surfaced the SSDP failure and the
    // occupied UDP socket received no unsolicited wake packet.
    let stopped = cli_ok(&data, &["--dlna", r#"{"action":"stop"}"#]);
    assert_eq!(stopped["status"].as_str(), Some("stopped"), "{stopped}");

    let mut remaining_stdout = String::new();
    let _ = stdout_reader.read_to_string(&mut remaining_stdout);
    assert!(
        remaining_stdout.trim().is_empty(),
        "start CLI must not print duplicate JSON on exit: {remaining_stdout:?}"
    );
    let mut stderr_text = String::new();
    if let Some(mut stderr) = child.0.stderr.take() {
        let _ = stderr.read_to_string(&mut stderr_text);
    }
    let exit_status = child.0.wait().expect("server child exits");
    assert!(
        exit_status.success(),
        "server exited cleanly: {stderr_text}"
    );
    assert!(
        stderr_text.contains(&ssdp_port.to_string()),
        "CLI stderr must report the SSDP bind failure: {stderr_text:?}"
    );

    let mut probe = [0u8; 64];
    assert!(
        occupied.recv_from(&mut probe).is_err(),
        "stop must not send packets to the unrelated socket holding the SSDP port"
    );
}

#[test]
fn rpc_and_mcp_surface_ssdp_bind_failure_while_preserving_http_and_other_tools() {
    let scratch = Scratch::new("ssdp-bind-conflict-rpc");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, clip_bytes) = populate_library(&library);

    let occupied = UdpSocket::bind("0.0.0.0:0").expect("occupy UDP port");
    let ssdp_port = occupied.local_addr().expect("local addr").port();
    let http_port = free_port();

    settings_set(&data, &format!("dlna.library_root={}", library.display()));
    settings_set(&data, &format!("dlna.http_port={http_port}"));
    settings_set(&data, &format!("dlna.ssdp_port={ssdp_port}"));
    settings_set(&data, "dlna.advertise_interval_seconds=3600");
    settings_set(&data, "daemon.mcp=true");

    struct ChildGuard(Child);
    impl Drop for ChildGuard {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    let mut serve = ChildGuard(
        command(&data, &["--serve", "0"])
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("mcp server starts"),
    );
    let mut stdout_reader = BufReader::new(serve.0.stdout.take().expect("stdout"));
    let mut line = String::new();
    stdout_reader.read_line(&mut line).expect("mcp url line");
    let _stdout_drain = thread::spawn(move || {
        let mut sink = Vec::new();
        let _ = stdout_reader.read_to_end(&mut sink);
    });
    let mcp_port = line
        .trim()
        .strip_prefix("http://127.0.0.1:")
        .and_then(|rest| rest.strip_suffix("/mcp"))
        .and_then(|raw| raw.parse::<u16>().ok())
        .expect("valid loopback mcp port");
    let key = fs::read_to_string(data.join("server.key"))
        .expect("server key")
        .trim()
        .to_owned();

    let post_rpc = |body: Value| -> Value {
        let reply = http(
            mcp_port,
            "POST",
            "/mcp",
            &[
                ("Authorization", &format!("Bearer {key}")),
                ("Content-Type", "application/json"),
            ],
            body.to_string().as_bytes(),
        );
        assert_eq!(reply.status, 200, "{}", reply.text());
        serde_json::from_slice(&reply.body).expect("rpc json")
    };

    // MCP tools/call start reports degraded + exact SSDP error in both text and structuredContent.
    let start_env = post_rpc(json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "dlna", "arguments": {"action": "start"}}
    }));
    let start_res = &start_env["result"];
    assert_eq!(start_res["isError"].as_bool(), Some(false), "{start_env}");
    let started_text: Value = serde_json::from_str(
        start_res["content"][0]["text"]
            .as_str()
            .expect("content text"),
    )
    .expect("parsed start JSON");
    let started_struct = &start_res["structuredContent"];
    assert_eq!(&started_text, started_struct);
    assert_eq!(
        started_struct["status"].as_str(),
        Some("degraded"),
        "{started_struct}"
    );
    assert_eq!(
        started_struct["degraded"].as_bool(),
        Some(true),
        "{started_struct}"
    );
    assert_eq!(
        started_struct["http_status"].as_str(),
        Some("running"),
        "{started_struct}"
    );
    assert_eq!(
        started_struct["ssdp_status"].as_str(),
        Some("failed"),
        "{started_struct}"
    );
    assert_eq!(
        started_struct["ssdp_bound"].as_bool(),
        Some(false),
        "{started_struct}"
    );
    assert_eq!(
        started_struct["discovery_available"].as_bool(),
        Some(false),
        "{started_struct}"
    );
    let ssdp_error = started_struct["ssdp_error"]
        .as_str()
        .expect("RPC start carries ssdp_error");
    assert!(ssdp_error.contains(&ssdp_port.to_string()), "{ssdp_error}");

    // MCP tools/call status and direct JSON-RPC method `dlna` both report the SSDP failure.
    let status_mcp = post_rpc(json!({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": "dlna", "arguments": {"action": "status"}}
    }));
    let mcp_sc = &status_mcp["result"]["structuredContent"];
    assert_eq!(mcp_sc["status"].as_str(), Some("degraded"), "{status_mcp}");
    assert_eq!(
        mcp_sc["ssdp_status"].as_str(),
        Some("failed"),
        "{status_mcp}"
    );
    assert_eq!(
        mcp_sc["ssdp_error"].as_str(),
        Some(ssdp_error),
        "{status_mcp}"
    );

    let status_direct = post_rpc(json!({
        "jsonrpc": "2.0",
        "id": 3,
        "method": "dlna",
        "params": {"action": "status"}
    }));
    let direct_res = &status_direct["result"];
    assert_eq!(
        direct_res["status"].as_str(),
        Some("degraded"),
        "{status_direct}"
    );
    assert_eq!(
        direct_res["ssdp_status"].as_str(),
        Some("failed"),
        "{status_direct}"
    );
    assert_eq!(
        direct_res["ssdp_error"].as_str(),
        Some(ssdp_error),
        "{status_direct}"
    );

    // Media serving, DLNA browse, and unrelated RPC tools remain fully operational.
    let served = http(http_port, "GET", "/content/1", &[], &[]);
    assert_eq!(served.status, 200);
    assert_eq!(served.body, clip_bytes);

    let browse_rpc = post_rpc(json!({
        "jsonrpc": "2.0",
        "id": 4,
        "method": "dlna",
        "params": {"action": "browse", "object_id": "0"}
    }));
    assert_eq!(
        browse_rpc["result"]["count"].as_u64(),
        Some(3),
        "{browse_rpc}"
    );

    let unrelated = post_rpc(json!({
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {"name": "settings_get", "arguments": {"key": "dlna.ssdp_port"}}
    }));
    assert_eq!(
        unrelated["result"]["isError"].as_bool(),
        Some(false),
        "{unrelated}"
    );

    // Stop cleanly through RPC.
    let stopped = post_rpc(json!({
        "jsonrpc": "2.0",
        "id": 6,
        "method": "dlna",
        "params": {"action": "stop"}
    }));
    assert_eq!(
        stopped["result"]["status"].as_str(),
        Some("stopped"),
        "{stopped}"
    );
    drop(occupied);
}

#[test]
fn resource_parameters_are_configurable_via_cli_settings_and_yolo_lifts_caps() {
    let scratch = Scratch::new("resource-params-e2e");
    let data = scratch.data();
    let library = scratch.library();
    let (_clip, _tone, clip_bytes) = populate_library(&library);

    let custom_settings = [
        ("dlna.connection_stack_bytes", 3 * 1024 * 1024i64),
        ("dlna.connection_io_buffer_bytes", 131_072),
        ("dlna.header_working_set_bytes", 512),
        ("dlna.read_timeout_ms", 15_000),
        ("dlna.write_timeout_ms", 20_000),
        ("dlna.ssdp_read_timeout_ms", 250),
        ("dlna.request_buffer_bytes", 1024),
        ("dlna.request_chunk_bytes", 256),
        ("dlna.max_request_body_bytes", 256),
    ];
    settings_set(&data, "memory_budget.mode=standard");
    for (key, value) in custom_settings {
        settings_set(&data, &format!("{key}={value}"));
        let readback = cli_ok(&data, &["--settings-get", key]);
        assert_eq!(readback["value"].as_i64(), Some(value), "{key}: {readback}");
    }

    let server = ServerChild::start(&data, &library);
    let status = cli_ok(&data, &["--dlna", r#"{"action":"status"}"#]);
    assert_eq!(
        status["connection_stack_bytes"].as_u64(),
        Some(3 * 1024 * 1024),
        "{status}"
    );
    assert_eq!(
        status["connection_io_buffer_bytes"].as_u64(),
        Some(131_072),
        "{status}"
    );
    assert_eq!(
        status["header_working_set_bytes"].as_u64(),
        Some(512),
        "{status}"
    );
    assert_eq!(status["read_timeout_ms"].as_u64(), Some(15_000), "{status}");
    assert_eq!(
        status["write_timeout_ms"].as_u64(),
        Some(20_000),
        "{status}"
    );
    assert_eq!(
        status["ssdp_read_timeout_ms"].as_u64(),
        Some(250),
        "{status}"
    );
    assert_eq!(
        status["request_buffer_bytes"].as_u64(),
        Some(1024),
        "{status}"
    );
    assert_eq!(
        status["request_chunk_bytes"].as_u64(),
        Some(256),
        "{status}"
    );

    // Real media streaming still delivers exact bytes with custom I/O buffer & chunk size.
    let served = http(server.http_port, "GET", "/content/1", &[], &[]);
    assert_eq!(served.status, 200);
    assert_eq!(served.body, clip_bytes);

    // Oversized headers beyond configured header_working_set_bytes + max_request_body_bytes
    // return 413 in Standard mode.
    let big_headers = format!(
        "GET /description.xml HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Pad: {}\r\nConnection: close\r\n\r\n",
        server.http_port,
        "H".repeat(2048)
    );
    let (std_status, std_reply) = raw_status(server.http_port, &big_headers);
    assert_eq!(std_status, 413, "{std_reply}");
    server.stop(&data);

    // In YOLO mode, software budget caps are lifted for the same large headers and body.
    settings_set(&data, "memory_budget.mode=yolo");
    let yolo = ServerChild::start(&data, &library);
    let big_headers_yolo = format!(
        "GET /description.xml HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nX-Pad: {}\r\nConnection: close\r\n\r\n",
        yolo.http_port,
        "H".repeat(2048)
    );
    let (yolo_status, yolo_reply) = raw_status(yolo.http_port, &big_headers_yolo);
    assert_eq!(yolo_status, 200, "{yolo_reply}");
    yolo.stop(&data);
}
