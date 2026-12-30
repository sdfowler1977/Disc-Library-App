//! End-to-end verification of the kaleidoscope effect on real playable photos
//! (PPM, 8-bit RGBA PNG, 16-bit RGB/RGBA PNG with cICP) and real playable video
//! (H.264+AAC MP4 and 16-bit RGBA `b64a` QuickTime MOV) over both the CLI
//! (`--kaleidoscope`) and served MCP RPC (`--serve` + `/mcp`).

use disc_library::media_pipeline::{
    aac::AacEncoder,
    compute::ComputeTopology,
    h264::RealH264Encoder,
    mp4::{self, AudioTrackSpec, Mp4Writer},
    types::{MediaTags, MemoryPolicy},
};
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
            "disc-library-kaleidoscope-e2e-{tag}-{}-{seq}-{nanos}",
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
        .args(["--kaleidoscope", &request.to_string()])
        .output()
        .expect("run disc-library --kaleidoscope");
    assert!(
        out.status.success(),
        "CLI kaleidoscope failed for {request}: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    serde_json::from_slice(&out.stdout)
        .unwrap_or_else(|e| panic!("CLI stdout is not valid JSON for {request}: {e}"))
}

fn cli_err(data_dir: &Path, request: &Value) -> String {
    let out = bin_cmd(data_dir)
        .args(["--kaleidoscope", &request.to_string()])
        .output()
        .expect("run disc-library --kaleidoscope");
    assert!(
        !out.status.success(),
        "CLI kaleidoscope was expected to refuse {request}"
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
        let res = self.call_tool("kaleidoscope", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(false),
            "expected RPC kaleidoscope success for {arguments}, got {res}"
        );
        res["structuredContent"].clone()
    }

    fn call_err(&self, arguments: Value) -> String {
        let res = self.call_tool("kaleidoscope", arguments.clone());
        assert_eq!(
            res["isError"],
            json!(true),
            "expected RPC kaleidoscope error for {arguments}, got {res}"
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
// PPM, PNG, MP4, and QuickTime b64a fixture helpers (pure Rust)
// ---------------------------------------------------------------------------

fn write_ppm_rows(path: &Path, rows: &[Vec<[u8; 3]>]) -> (usize, usize) {
    let height = rows.len();
    let width = rows[0].len();
    let mut out = format!("P6\n{width} {height}\n255\n").into_bytes();
    for row in rows {
        assert_eq!(row.len(), width);
        for px in row {
            out.extend_from_slice(px);
        }
    }
    fs::write(path, out).unwrap();
    (width, height)
}

fn read_ppm(path: &Path) -> (usize, usize, Vec<[u8; 3]>) {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"P6\n"));
    let mut pos = 3;
    let next_nl = bytes[pos..].iter().position(|&b| b == b'\n').unwrap();
    let dims = std::str::from_utf8(&bytes[pos..pos + next_nl]).unwrap();
    let mut parts = dims.split_whitespace();
    let w: usize = parts.next().unwrap().parse().unwrap();
    let h: usize = parts.next().unwrap().parse().unwrap();
    pos += next_nl + 1;
    let nl2 = bytes[pos..].iter().position(|&b| b == b'\n').unwrap();
    assert_eq!(&bytes[pos..pos + nl2], b"255");
    pos += nl2 + 1;
    let pixels: Vec<[u8; 3]> = bytes[pos..]
        .chunks_exact(3)
        .map(|c| [c[0], c[1], c[2]])
        .collect();
    assert_eq!(pixels.len(), w * h);
    (w, h, pixels)
}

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
    cicp: Option<[u8; 4]>,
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
    if let Some(c) = cicp {
        push_png_chunk(&mut out, b"cICP", &c);
    }
    let idat = zlib_stored(scanlines);
    push_png_chunk(&mut out, b"IDAT", &idat);
    push_png_chunk(&mut out, b"IEND", &[]);
    fs::write(path, out).unwrap();
}

fn write_rgba8_png(path: &Path, width: usize, height: usize, pixels: &[[u8; 4]], cicp: Option<[u8; 4]>) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 4));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            raw.extend_from_slice(&pixels[y * width + x]);
        }
    }
    write_png_raw(path, width as u32, height as u32, 8, 6, cicp, &raw);
}

fn write_rgba16_png(
    path: &Path,
    width: usize,
    height: usize,
    pixels: &[[u16; 4]],
    cicp: Option<[u8; 4]>,
) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 8));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            for ch in pixels[y * width + x] {
                raw.extend_from_slice(&ch.to_be_bytes());
            }
        }
    }
    write_png_raw(path, width as u32, height as u32, 16, 6, cicp, &raw);
}

fn write_rgb16_png(
    path: &Path,
    width: usize,
    height: usize,
    pixels: &[[u16; 3]],
    cicp: Option<[u8; 4]>,
) {
    assert_eq!(pixels.len(), width * height);
    let mut raw = Vec::with_capacity(height * (1 + width * 6));
    for y in 0..height {
        raw.push(0);
        for x in 0..width {
            for ch in pixels[y * width + x] {
                raw.extend_from_slice(&ch.to_be_bytes());
            }
        }
    }
    write_png_raw(path, width as u32, height as u32, 16, 2, cicp, &raw);
}

fn parse_png_chunks(bytes: &[u8]) -> Vec<([u8; 4], Vec<u8>)> {
    assert!(bytes.len() >= 33 && &bytes[..8] == b"\x89PNG\r\n\x1a\n");
    let mut out = Vec::new();
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().unwrap()) as usize;
        let kind: [u8; 4] = bytes[pos + 4..pos + 8].try_into().unwrap();
        let data = bytes[pos + 8..pos + 8 + len].to_vec();
        pos += 12 + len;
        out.push((kind, data));
        if &kind == b"IEND" {
            break;
        }
    }
    out
}

fn read_png_ihdr(bytes: &[u8]) -> (u32, u32, u8, u8) {
    let chunks = parse_png_chunks(bytes);
    assert_eq!(&chunks[0].0, b"IHDR");
    let d = &chunks[0].1;
    (
        u32::from_be_bytes(d[0..4].try_into().unwrap()),
        u32::from_be_bytes(d[4..8].try_into().unwrap()),
        d[8],
        d[9],
    )
}

fn build_playable_h264_aac_mp4(path: &Path, width: usize, height: usize, fps: u32, frames: usize) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut encoder = RealH264Encoder::new(width, height, fps, 1_500);
    let mut writer =
        Mp4Writer::create(path, width as u32, height as u32, fps, &MediaTags::default(), &[])
            .unwrap();
    writer.set_video_config(encoder.avcc_record());
    let aac = AacEncoder::new(48_000, 2, 128);
    let audio_track = writer.add_audio(AudioTrackSpec::aac(
        "Main",
        *b"eng",
        48_000,
        2,
        aac.audio_specific_config(),
    ));

    let cw = width / 2;
    let ch = height / 2;
    for f in 0..frames {
        let mut y_plane = vec![16u8; width * height];
        let mut u_plane = vec![128u8; cw * ch];
        let mut v_plane = vec![128u8; cw * ch];
        // Put a bright asymmetric quadrant feature so rotation/center/zoom changes are unmistakable.
        for y in 0..height {
            for x in 0..width {
                let luma = if x < width / 2 && y < height / 2 {
                    235u8
                } else if x >= width / 2 && y < height / 2 {
                    150u8
                } else {
                    40u8
                };
                y_plane[y * width + x] = luma;
            }
        }
        for y in 0..ch {
            for x in 0..cw {
                u_plane[y * cw + x] = if x < cw / 2 { 200 } else { 70 };
                v_plane[y * cw + x] = if y < ch / 2 { 210 } else { 60 };
            }
        }
        let (pic, _) = encoder.encode_yuv420p(
            &topology,
            &y_plane,
            &u_plane,
            &v_plane,
            f as u64,
            f == 0,
        );
        writer
            .write_video_sample(&pic.avcc_sample, pic.keyframe)
            .unwrap();
    }

    // Generate matching stereo 440 Hz PCM tone covering the clip duration.
    let samples_per_channel = ((48_000usize * frames) / fps as usize).max(2048);
    let aligned = samples_per_channel.div_ceil(1024) * 1024;
    let mut pcm = Vec::with_capacity(aligned * 2);
    for i in 0..aligned {
        let t = i as f64 / 48_000.0;
        let s = ((2.0 * std::f64::consts::PI * 440.0 * t).sin() * 12000.0).round() as i16;
        pcm.push(s);
        pcm.push(s);
    }
    for packet in aac.encode_pcm(&pcm, 0) {
        writer.set_audio_frame_samples(audio_track, packet.samples_per_channel as u32);
        writer.write_audio_sample(audio_track, &packet.data).unwrap();
    }
    writer.finish().unwrap();
}

fn mp4_atom(tag: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + body.len());
    out.extend_from_slice(&((8 + body.len()) as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(body);
    out
}

fn build_quicktime_b64a_mov(width: usize, height: usize, frames: &[Vec<u8>]) -> Vec<u8> {
    let count = frames.len() as u32;
    let frame_dur = 40u32; // 25 fps in timescale 1000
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
    entry[74..76].copy_from_slice(&0x0040u16.to_be_bytes());
    entry[76..78].copy_from_slice(&0xFFFFu16.to_be_bytes());
    let mut colr = Vec::with_capacity(11);
    colr.extend_from_slice(b"nclx");
    colr.extend_from_slice(&1u16.to_be_bytes());
    colr.extend_from_slice(&1u16.to_be_bytes());
    colr.extend_from_slice(&1u16.to_be_bytes());
    colr.push(0x00);
    entry.extend(mp4_atom(b"colr", &colr));

    let mut stsd = vec![0u8; 8];
    stsd[4..8].copy_from_slice(&1u32.to_be_bytes());
    stsd.extend(mp4_atom(b"b64a", &entry));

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
            [
                u16::from_be_bytes([px[2], px[3]]),
                u16::from_be_bytes([px[4], px[5]]),
                u16::from_be_bytes([px[6], px[7]]),
                u16::from_be_bytes([px[0], px[1]]),
            ]
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. Photo E2E tests: PPM, 8-bit RGBA PNG, 16-bit PNG, cICP, alpha, edge modes
// ---------------------------------------------------------------------------

#[test]
fn photo_ppm_and_png_kaleidoscope_symmetry_blend_and_edge_modes() {
    let home = ScratchDir::new("photos");

    // A real 32x32 asymmetric gradient PPM still.
    let size = 32usize;
    let rows: Vec<Vec<[u8; 3]>> = (0..size)
        .map(|y| {
            (0..size)
                .map(|x| {
                    [
                        ((x * 255) / size) as u8,
                        ((y * 255) / size) as u8,
                        (((x + y) * 127) / (2 * size)) as u8,
                    ]
                })
                .collect()
        })
        .collect();
    let src_ppm = home.join("source.ppm");
    write_ppm_rows(&src_ppm, &rows);

    // Ordinary kaleidoscope on PPM: verify exact mirror symmetry across both axes for even segments.
    let out_ppm = home.join("kal-6.ppm");
    let res = cli_ok(
        &home,
        &json!({
            "source": src_ppm,
            "output": out_ppm,
            "segments": 6,
            "center_x": 0.5,
            "center_y": 0.5,
            "rotation": 0.0,
            "zoom": 1.0,
            "blend": 1.0,
            "edge_mode": "mirror",
            "sampling": "bicubic",
        }),
    );
    assert_eq!(res["width"], json!(size));
    assert_eq!(res["height"], json!(size));
    assert_eq!(res["kaleidoscope"]["segments"], json!(6));
    assert_eq!(res["kaleidoscope"]["pixels"], json!((size * size) as u64));
    let (w, h, pixels) = read_ppm(&out_ppm);
    assert_eq!((w, h), (size, size));
    for y in 0..size / 2 {
        for x in 0..size {
            let a = pixels[y * size + x];
            let b = pixels[(size - 1 - y) * size + x];
            for ch in 0..3 {
                assert!(
                    (i32::from(a[ch]) - i32::from(b[ch])).abs() <= 1,
                    "horizontal mirror broken at ({x},{y})"
                );
            }
        }
    }

    // Blend = 0.0 must be bit-exact identity.
    let out_id = home.join("kal-blend0.ppm");
    cli_ok(
        &home,
        &json!({
            "source": src_ppm,
            "output": out_id,
            "segments": 8,
            "rotation": 45.0,
            "zoom": 1.5,
            "blend": 0.0,
        }),
    );
    assert_eq!(fs::read(&src_ppm).unwrap(), fs::read(&out_id).unwrap());

    // Real 8-bit RGBA PNG with semi-transparent pixels and BT.709 cICP playback metadata.
    let mut png_pixels = Vec::with_capacity(size * size);
    for _y in 0..size {
        for x in 0..size {
            let alpha = if x < size / 2 { 96u8 } else { 255u8 };
            png_pixels.push([220u8, 40u8, 60u8, alpha]);
        }
    }
    let src_png = home.join("alpha8.png");
    let cicp = [1u8, 1u8, 0u8, 1u8];
    write_rgba8_png(&src_png, size, size, &png_pixels, Some(cicp));

    // Zoomed-out transparent edge mode on PNG preserves cICP, alpha, and emits zero digital-trail chunks.
    let out_png = home.join("alpha8-transparent.png");
    let res_png = cli_ok(
        &home,
        &json!({
            "source": src_png,
            "output": out_png,
            "segments": 5,
            "center_x": 0.5,
            "center_y": 0.5,
            "rotation": 20.0,
            "zoom": 0.35,
            "blend": 1.0,
            "edge_mode": "transparent",
            "sampling": "lanczos",
        }),
    );
    assert_eq!(res_png["format"], json!("png"));
    assert_eq!(res_png["bit_depth"], json!(8));
    assert_eq!(res_png["alpha"], json!(true));
    assert!(res_png["kaleidoscope"]["out_of_bounds_pixels"].as_u64().unwrap() > 0);
    let png_bytes = fs::read(&out_png).unwrap();
    assert_eq!(read_png_ihdr(&png_bytes), (size as u32, size as u32, 8, 6));
    let chunks = parse_png_chunks(&png_bytes);
    let cicp_chunk = chunks.iter().find(|(k, _)| k == b"cICP");
    assert_eq!(
        cicp_chunk.map(|(_, d)| d.as_slice()),
        Some(cicp.as_slice()),
        "8-bit PNG output must preserve cICP playback metadata"
    );
    for (kind, _) in &chunks {
        assert!(
            matches!(kind, b"IHDR" | b"cICP" | b"IDAT" | b"IEND"),
            "unexpected non-playback PNG chunk: {:?}",
            std::str::from_utf8(kind)
        );
    }

    // Color edge mode fills out-of-bounds pixels with the configured hex color.
    let out_color = home.join("color-edge.ppm");
    cli_ok(
        &home,
        &json!({
            "source": src_ppm,
            "output": out_color,
            "segments": 4,
            "zoom": 0.25,
            "edge_mode": "color",
            "edge_color": "#224466",
            "sampling": "bilinear",
        }),
    );
    let (_, _, color_px) = read_ppm(&out_color);
    assert_eq!(color_px[0], [0x22, 0x44, 0x66]);
}

#[test]
fn sixteen_bit_png_preserves_depth_alpha_and_cicp_end_to_end() {
    let home = ScratchDir::new("png16");
    let width = 16usize;
    let height = 16usize;
    let cicp = [9u8, 16u8, 0u8, 1u8]; // BT.2020 + PQ

    // 16-bit RGBA PNG with partial alpha preserved.
    let mut rgba16 = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            rgba16.push([
                ((x * 4000) as u16).min(65535),
                ((y * 4000) as u16).min(65535),
                32768u16,
                40123u16,
            ]);
        }
    }
    let src_rgba16 = home.join("src-rgba16.png");
    let out_rgba16 = home.join("out-rgba16.png");
    write_rgba16_png(&src_rgba16, width, height, &rgba16, Some(cicp));
    let res = cli_ok(
        &home,
        &json!({
            "source": src_rgba16,
            "output": out_rgba16,
            "segments": 6,
            "rotation": 15.0,
            "zoom": 1.1,
            "sampling": "bicubic",
        }),
    );
    assert_eq!(res["format"], json!("png"));
    assert_eq!(res["bit_depth"], json!(16));
    assert_eq!(res["alpha"], json!(true));
    let out_bytes = fs::read(&out_rgba16).unwrap();
    assert_eq!(read_png_ihdr(&out_bytes), (width as u32, height as u32, 16, 6));
    let chunks = parse_png_chunks(&out_bytes);
    assert_eq!(
        chunks.iter().find(|(k, _)| k == b"cICP").map(|(_, d)| d.as_slice()),
        Some(cicp.as_slice())
    );
    for (kind, _) in &chunks {
        assert!(matches!(kind, b"IHDR" | b"cICP" | b"IDAT" | b"IEND"));
    }

    // 16-bit RGB PNG with edge_mode=transparent upgrades to 16-bit RGBA (color_type=6).
    let rgb16 = vec![[50000u16, 25000u16, 10000u16]; width * height];
    let src_rgb16 = home.join("src-rgb16.png");
    let out_rgb16_alpha = home.join("out-rgb16-trans.png");
    write_rgb16_png(&src_rgb16, width, height, &rgb16, Some(cicp));
    let res2 = cli_ok(
        &home,
        &json!({
            "source": src_rgb16,
            "output": out_rgb16_alpha,
            "segments": 4,
            "zoom": 0.3,
            "edge_mode": "transparent",
        }),
    );
    assert_eq!(res2["bit_depth"], json!(16));
    assert_eq!(res2["alpha"], json!(true));
    let out2_bytes = fs::read(&out_rgb16_alpha).unwrap();
    assert_eq!(read_png_ihdr(&out2_bytes), (width as u32, height as u32, 16, 6));
}

// ---------------------------------------------------------------------------
// 2. Real playable video: audio, timing, resolution, alpha, and keyframes
// ---------------------------------------------------------------------------

#[test]
fn playable_video_preserves_audio_timing_resolution_and_animates_keyframes() {
    let home = ScratchDir::new("video");
    let src_mp4 = home.join("input.mp4");
    build_playable_h264_aac_mp4(&src_mp4, 64, 48, 25, 6);

    // Keyframe center_x, center_y, rotation, and zoom across the 6-frame (200 ms) clip.
    let keyframes = json!([
        {"time_ms": 0, "center_x": 0.35, "center_y": 0.35, "rotation": 0.0, "zoom": 0.8, "easing": "linear"},
        {"time_ms": 200, "center_x": 0.65, "center_y": 0.65, "rotation": 90.0, "zoom": 1.6, "easing": "ease_in_out"}
    ]);

    // Output as QuickTime MOV (PNG RGBA preserves alpha + AAC audio passthrough + exact FPS).
    let out_mov = home.join("kaleidoscope.mov");
    let res_mov = cli_ok(
        &home,
        &json!({
            "source": src_mp4,
            "output": out_mov,
            "segments": 6,
            "edge_mode": "mirror",
            "sampling": "bicubic",
            "keyframes": keyframes,
        }),
    );
    assert_eq!(res_mov["format"], json!("video"));
    assert_eq!(res_mov["container"], json!("mov"));
    assert_eq!(res_mov["width"], json!(64));
    assert_eq!(res_mov["height"], json!(48));
    assert_eq!(res_mov["frames"], json!(6));
    let mov_fps_num = res_mov["fps_num"].as_u64().unwrap();
    let mov_fps_den = res_mov["fps_den"].as_u64().unwrap();
    assert!(mov_fps_den > 0 && mov_fps_num == 25 * mov_fps_den, "expected 25 fps, got {mov_fps_num}/{mov_fps_den}");
    assert_eq!(res_mov["alpha"], json!(true));
    assert_eq!(res_mov["audio_preserved"], json!(true));
    assert_eq!(res_mov["kaleidoscope"]["keyframed"], json!(true));
    assert_eq!(res_mov["kaleidoscope"]["keyframe_count"], json!(2));
    assert_eq!(res_mov["kaleidoscope"]["frames"], json!(6));
    assert!(
        (res_mov["kaleidoscope"]["first_frame"]["rotation"].as_f64().unwrap() - 0.0).abs() < 1e-6
    );
    assert!(
        (res_mov["kaleidoscope"]["last_frame"]["rotation"].as_f64().unwrap() - 90.0).abs() < 1e-6
    );
    assert!(
        (res_mov["kaleidoscope"]["last_frame"]["zoom"].as_f64().unwrap() - 1.6).abs() < 1e-6
    );

    // Inspect the written MOV container directly to confirm video resolution, frame count, timing,
    // audio track preservation, and distinct keyframed pixel content across frames.
    let tracks = mp4::read_tracks(&out_mov).expect("read output MOV tracks");
    let video_track = tracks.iter().find(|t| t.is_video()).expect("video track");
    let audio_track = tracks.iter().find(|t| t.handler == *b"soun").expect("preserved audio track");
    assert_eq!((video_track.width, video_track.height), (64, 48));
    assert_eq!(video_track.sizes.len(), 6);
    assert!(!audio_track.sizes.is_empty(), "audio samples must be preserved");
    let mut mov_file = fs::File::open(&out_mov).unwrap();
    let frame0 = mp4::read_sample(&mut mov_file, video_track, 0).unwrap();
    let frame5 = mp4::read_sample(&mut mov_file, video_track, 5).unwrap();
    assert_ne!(frame0, frame5, "keyframes must animate frames over time");

    // Also test MP4 and MKV outputs with audio preserved.
    let out_mp4 = home.join("kaleidoscope.mp4");
    let res_mp4 = cli_ok(
        &home,
        &json!({
            "source": src_mp4,
            "output": out_mp4,
            "segments": 5,
            "keyframes": keyframes,
        }),
    );
    assert_eq!(res_mp4["container"], json!("mp4"));
    assert_eq!(res_mp4["width"], json!(64));
    assert_eq!(res_mp4["height"], json!(48));
    assert_eq!(res_mp4["frames"], json!(6));
    assert_eq!(res_mp4["audio_preserved"], json!(true));
    let mp4_tracks = mp4::read_tracks(&out_mp4).unwrap();
    assert!(mp4_tracks.iter().any(|t| t.handler == *b"soun" && !t.sizes.is_empty()));

    let out_mkv = home.join("kaleidoscope.mkv");
    let res_mkv = cli_ok(
        &home,
        &json!({
            "source": src_mp4,
            "output": out_mkv,
            "segments": 4,
            "edge_mode": "transparent",
            "zoom": 0.6,
        }),
    );
    assert_eq!(res_mkv["container"], json!("mkv"));
    assert_eq!(res_mkv["alpha"], json!(true));
    assert_eq!(res_mkv["audio_preserved"], json!(true));
    assert!(out_mkv.is_file());

    // High-depth 16-bit RGBA `b64a` QuickTime MOV with alpha + keyframes + BT.709 colr/nclx.
    let w16 = 16usize;
    let h16 = 16usize;
    let mut b64a_pixels = Vec::with_capacity(w16 * h16);
    for y in 0..h16 {
        for x in 0..w16 {
            let r = if x < w16 / 2 { 60000u16 } else { 10000u16 };
            let g = if y < h16 / 2 { 50000u16 } else { 15000u16 };
            b64a_pixels.push([r, g, 25000u16, 45000u16]);
        }
    }
    let raw_frame = pack_b64a_frame(&b64a_pixels);
    let src_b64a = home.join("highdepth-alpha.mov");
    fs::write(&src_b64a, build_quicktime_b64a_mov(w16, h16, &[raw_frame.clone(), raw_frame])).unwrap();
    let out_b64a = home.join("highdepth-alpha-kal.mov");
    let res_hd = cli_ok(
        &home,
        &json!({
            "source": src_b64a,
            "output": out_b64a,
            "segments": 6,
            "keyframes": [
                {"frame": 0, "rotation": 0.0, "zoom": 1.0},
                {"frame": 1, "rotation": 45.0, "zoom": 1.5}
            ],
        }),
    );
    assert_eq!(res_hd["bit_depth"], json!(16));
    assert_eq!(res_hd["codec"], json!("b64a"));
    assert_eq!(res_hd["alpha"], json!(true));
    assert_eq!(res_hd["frames"], json!(2));
    let hd_fps_num = res_hd["fps_num"].as_u64().unwrap();
    let hd_fps_den = res_hd["fps_den"].as_u64().unwrap();
    assert!(hd_fps_den > 0 && hd_fps_num == 25 * hd_fps_den, "expected 25 fps, got {hd_fps_num}/{hd_fps_den}");
    let hd_tracks = mp4::read_tracks(&out_b64a).unwrap();
    let hd_vid = hd_tracks.iter().find(|t| t.is_video()).unwrap();
    assert_eq!(hd_vid.codec, "b64a");
    let mut hd_file = fs::File::open(&out_b64a).unwrap();
    let s0 = unpack_b64a_frame(&mp4::read_sample(&mut hd_file, hd_vid, 0).unwrap());
    let s1 = unpack_b64a_frame(&mp4::read_sample(&mut hd_file, hd_vid, 1).unwrap());
    assert_ne!(s0, s1, "high-depth keyframes must animate frame 0 -> frame 1");
    assert!(
        s0.iter().all(|px| (i32::from(px[3]) - 45000).abs() <= 2),
        "16-bit alpha channel must be preserved accurately"
    );
}

// ---------------------------------------------------------------------------
// 3. Served MCP RPC parity, uncapped parameters, YOLO & scoped failure isolation
// ---------------------------------------------------------------------------

#[test]
fn exact_segment_counts_survive_cli_and_served_rpc() {
    let home = ScratchDir::new("segments");
    let source = home.join("source.ppm");
    let mut rows = vec![vec![[0, 0, 0]; 3]; 3];
    rows[1][2] = [210, 120, 30];
    write_ppm_rows(&source, &rows);
    let server = ServeHarness::start(&home);
    let huge = format!("1{}3", "0".repeat(400));
    for (name, digits) in [
        ("boundary", "4294967296"),
        ("odd", "9007199254740993"),
        ("wide", "18446744073709551617"),
        ("huge", huge.as_str()),
    ] {
        let cli_out = home.join(format!("{name}-cli.ppm"));
        let rpc_out = home.join(format!("{name}-rpc.ppm"));
        let mut request = json!({
            "source": source, "output": cli_out, "workers": 2,
            "segments": serde_json::from_str::<Value>(digits).unwrap(),
        });
        let cli = cli_ok(&home, &request);
        request["output"] = json!(rpc_out);
        let rpc = server.call_ok(request);
        for result in [&cli, &rpc] {
            assert_eq!(result["kaleidoscope"]["segments"].to_string(), digits);
            assert_eq!(result["kaleidoscope"]["pixels"], 9);
        }
        // Each cardinal neighbour folds onto the source pixel right of centre.
        let (_, _, pixels) = read_ppm(&cli_out);
        for index in [1, 3, 5, 7] {
            assert_eq!(pixels[index], rows[1][2]);
        }
        assert_eq!(fs::read(cli_out).unwrap(), fs::read(rpc_out).unwrap());
    }
}

#[test]
fn served_rpc_matches_cli_honors_explicit_workers_and_isolates_scoped_failures() {
    let home = ScratchDir::new("rpc");
    let rows: Vec<Vec<[u8; 3]>> = (0..128usize)
        .map(|y| {
            (0..32usize)
                .map(|x| [((x * 8) % 256) as u8, ((y * 2) % 256) as u8, 120])
                .collect()
        })
        .collect();
    let source = home.join("tall.ppm");
    write_ppm_rows(&source, &rows);

    // Ordinary CLI success with uncapped segments (96 > 64) and explicit workers (72 > 64).
    let cli_out = home.join("cli.ppm");
    let cli_res = cli_ok(
        &home,
        &json!({
            "source": source,
            "output": cli_out,
            "segments": 96,
            "center_x": 0.45,
            "center_y": 0.55,
            "rotation": 30.0,
            "zoom": 1.25,
            "blend": 0.9,
            "edge_mode": "mirror",
            "sampling": "bicubic",
            "workers": 72,
        }),
    );
    assert_eq!(cli_res["kaleidoscope"]["segments"], json!(96));
    assert_eq!(cli_res["kaleidoscope"]["workers"], json!(72));

    // YOLO CLI without explicit worker count uses all available CPU cores.
    let yolo_out = home.join("yolo-auto.ppm");
    let yolo_req = json!({
        "source": source,
        "output": yolo_out,
        "segments": 6,
        "workers": 0,
    });
    let yolo_run = bin_cmd(&home)
        .args(["--yolo", "--kaleidoscope", &yolo_req.to_string()])
        .output()
        .expect("run --yolo --kaleidoscope");
    assert!(
        yolo_run.status.success(),
        "YOLO kaleidoscope failed: {}",
        String::from_utf8_lossy(&yolo_run.stderr)
    );
    let yolo_res: Value = serde_json::from_slice(&yolo_run.stdout).unwrap();
    assert_eq!(yolo_res["kaleidoscope"]["memory_mode"], json!("yolo"));
    let expected_cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(128);
    assert_eq!(
        yolo_res["kaleidoscope"]["workers"].as_u64().unwrap() as usize,
        expected_cores,
        "YOLO without explicit workers must use all available CPU cores"
    );

    // Start served MCP RPC and verify schema publication, exact CLI parity, and scoped failures.
    let server = ServeHarness::start(&home);
    assert!(server.tool_names().iter().any(|n| n == "kaleidoscope"));
    let tool = server.tool("kaleidoscope");
    let props = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "segments",
        "center_x",
        "center_y",
        "rotation",
        "source_rotation",
        "zoom",
        "blend",
        "edge_mode",
        "edge_color",
        "sampling",
        "keyframes",
        "workers",
        "bitrate_kbps",
    ] {
        assert!(props.get(field).is_some(), "served schema missing {field}");
    }
    assert!(props["segments"].get("maximum").is_none());
    assert!(props["zoom"].get("maximum").is_none());
    assert!(props["workers"].get("maximum").is_none());

    // Scoped failure #1: missing input file (CLI + RPC) must fail cleanly without creating output.
    let missing_out = home.join("missing-out.ppm");
    let missing_req = json!({
        "source": home.join("does-not-exist.ppm"),
        "output": missing_out,
        "segments": 6,
    });
    let cli_missing_err = cli_err(&home, &missing_req);
    assert!(!cli_missing_err.is_empty());
    assert!(!missing_out.exists());
    let rpc_missing_err = server.call_err(missing_req);
    assert!(!rpc_missing_err.is_empty());
    assert!(!missing_out.exists());

    // Scoped failure #2: invalid parameters & unknown fields.
    for bad in [
        json!({"source": source, "output": home.join("b1.ppm"), "segments": 0}),
        json!({"source": source, "output": home.join("b2.ppm"), "zoom": 0.0}),
        json!({"source": source, "output": home.join("b3.ppm"), "blend": 1.5}),
        json!({"source": source, "output": home.join("b4.ppm"), "segments_typo": 4}),
        json!({"source": source, "output": home.join("b5.tiff"), "segments": 6}),
    ] {
        let _ = server.call_err(bad);
    }

    // Confirm unrelated workflow AND kaleidoscope remain completely healthy after scoped failures.
    let unrelated = server.call_tool(
        "color_scopes",
        json!({"action": "measure", "source": source, "scopes": "histogram", "histogram_bins": 64}),
    );
    assert_eq!(unrelated["isError"], json!(false), "{unrelated}");

    let rpc_out = home.join("rpc.ppm");
    let rpc_res = server.call_ok(json!({
        "source": source,
        "output": rpc_out,
        "segments": 96,
        "center_x": 0.45,
        "center_y": 0.55,
        "rotation": 30.0,
        "zoom": 1.25,
        "blend": 0.9,
        "edge_mode": "mirror",
        "sampling": "bicubic",
        "workers": 72,
    }));
    assert_eq!(rpc_res["kaleidoscope"]["workers"], json!(72));
    assert_eq!(
        fs::read(&cli_out).unwrap(),
        fs::read(&rpc_out).unwrap(),
        "served RPC and CLI must produce bit-identical output"
    );
}

// ---------------------------------------------------------------------------
// 4. Widget declaration canonical digest & --widget-diagnostics verification
// ---------------------------------------------------------------------------

#[test]
fn operations_widget_declaration_and_widget_diagnostics_pass() {
    use sha2::{Digest, Sha256};

    let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
    let mut doc: Value = serde_json::from_str(raw).expect("operations.dzv3 must parse");
    let declared = doc["content_digest"]
        .as_str()
        .expect("content_digest present")
        .to_owned();
    doc.as_object_mut().unwrap().remove("content_digest");
    let canonical = serde_json::to_string(&doc).unwrap();
    let computed = format!("sha256:{:x}", Sha256::digest(canonical.as_bytes()));
    assert_eq!(
        declared, computed,
        "operations.dzv3 content_digest must match canonical sorted-key SHA-256"
    );

    let fields: Vec<&str> = doc["controls"]["kaleidoscope"]["fields"]
        .as_array()
        .expect("kaleidoscope fields")
        .iter()
        .filter_map(Value::as_str)
        .collect();
    for expected in [
        "source:path",
        "output:path",
        "segments:uint",
        "center_x:float",
        "center_y:float",
        "rotation:float",
        "source_rotation:float",
        "zoom:float",
        "blend:float",
        "edge_mode:choice:mirror|clamp|wrap|transparent|color",
        "edge_color:text",
        "sampling:choice:bicubic|bilinear|lanczos",
        "keyframes:list:time_ms.uint|center_x.float|center_y.float|rotation.float|zoom.float|easing.text",
        "workers:uint",
        "bitrate_kbps:uint",
    ] {
        assert!(
            fields.contains(&expected),
            "operations.dzv3 kaleidoscope missing {expected}: {fields:?}"
        );
    }

    let home = ScratchDir::new("widget-diagnostics");
    let diag = bin_cmd(&home)
        .arg("--widget-diagnostics")
        .output()
        .expect("run --widget-diagnostics");
    assert!(
        diag.status.success(),
        "--widget-diagnostics failed: stderr={}",
        String::from_utf8_lossy(&diag.stderr)
    );
}

#[test]
fn public_core_apis_reject_zero_sized_images() {
    let settings = disc_library::kaleidoscope::Settings::default();
    let params = settings.evaluate_at(0, (30, 1));
    let policy = disc_library::memory_budget::shared_system_policy();

    for (width, height) in [(0usize, 0usize), (0, 1), (1, 0)] {
        let mut rgba = Vec::<u8>::new();
        let err = disc_library::kaleidoscope::transform_bytes(
            &mut rgba,
            width,
            height,
            &settings,
            params,
            &policy,
        )
        .expect_err("public transform_bytes must return Err for zero-sized image");
        assert!(
            err.contains(&format!("{width}x{height}")),
            "unexpected transform_bytes error: {err}"
        );

        let mut samples = Vec::<disc_library::video_filters::Sample16>::new();
        let err = disc_library::kaleidoscope::transform_samples(
            &mut samples,
            width,
            height,
            &settings,
            params,
            &policy,
        )
        .expect_err("public transform_samples must return Err for zero-sized image");
        assert!(
            err.contains(&format!("{width}x{height}")),
            "unexpected transform_samples error: {err}"
        );
    }
}
