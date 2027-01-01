//! Exercise the shipped command, the served RPC and the settings registry
//! against real Sony Wave64 material.
//!
//! Every test builds its own `.w64` file from the GUID chunk layout the
//! container format defines, so nothing depends on a checked-in fixture.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const RATE: u32 = 48000;
const OP: &str = "wave64_import";
const FLAG: &str = "--wave64-import";

const GUID_RIFF: [u8; 16] = [
    0x72, 0x69, 0x66, 0x66, 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00,
    0x00,
];
const GUID_WAVE: [u8; 16] = [
    0x77, 0x61, 0x76, 0x65, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_FMT: [u8; 16] = [
    0x66, 0x6D, 0x74, 0x20, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_FACT: [u8; 16] = [
    0x66, 0x61, 0x63, 0x74, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_DATA: [u8; 16] = [
    0x64, 0x61, 0x74, 0x61, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];
const GUID_JUNK: [u8; 16] = [
    0x6A, 0x75, 0x6E, 0x6B, 0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB,
    0x8A,
];

/// One GUID-marked chunk: the marker, its 64-bit total size, the body, and the
/// pad that carries the whole footprint back to an 8-byte boundary.
fn chunk(guid: &[u8; 16], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(24 + body.len() + 7);
    out.extend_from_slice(guid);
    out.extend_from_slice(&((24 + body.len()) as u64).to_le_bytes());
    out.extend_from_slice(body);
    out.extend(std::iter::repeat_n(0u8, (8 - body.len() % 8) % 8));
    out
}

/// A bare WAVE `fmt ` body at the given geometry.
fn fmt_body(tag: u16, channels: u16, bits: u16) -> Vec<u8> {
    let block_align = bits / 8 * channels;
    let mut body = Vec::new();
    body.extend_from_slice(&tag.to_le_bytes());
    body.extend_from_slice(&channels.to_le_bytes());
    body.extend_from_slice(&RATE.to_le_bytes());
    body.extend_from_slice(&(RATE * u32::from(channels) * u32::from(bits) / 8).to_le_bytes());
    body.extend_from_slice(&block_align.to_le_bytes());
    body.extend_from_slice(&bits.to_le_bytes());
    body
}

/// Build one Wave64 file. `fact` adds a `fact` chunk and `junk` an optional
/// `junk` chunk between the format and the data.
fn wave64(tag: u16, channels: u16, bits: u16, data: &[u8], fact: Option<u64>, junk: bool) -> Vec<u8> {
    let fmt = chunk(&GUID_FMT, &fmt_body(tag, channels, bits));
    let fact = fact.map(|frames| chunk(&GUID_FACT, &frames.to_le_bytes()));
    let junk = if junk {
        Some(chunk(&GUID_JUNK, JUNK_BODY))
    } else {
        None
    };
    let data = chunk(&GUID_DATA, data);
    let inner = 16 + fmt.len() + fact.as_ref().map_or(0, Vec::len)
        + junk.as_ref().map_or(0, Vec::len)
        + data.len();
    let mut out = Vec::with_capacity(40 + inner);
    out.extend_from_slice(&GUID_RIFF);
    out.extend_from_slice(&((24 + inner) as u64).to_le_bytes());
    out.extend_from_slice(&GUID_WAVE);
    out.extend_from_slice(&fmt);
    if let Some(fact) = &fact {
        out.extend_from_slice(fact);
    }
    if let Some(junk) = &junk {
        out.extend_from_slice(junk);
    }
    out.extend_from_slice(&data);
    out
}

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "wave64-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.file(name);
        fs::write(&path, bytes).unwrap();
        path
    }
    fn cli(&self, args: &[&str]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .args(args)
            .env("DISC_LIBRARY_DATA", &self.0)
            .output()
            .unwrap()
    }
    fn success(&self, args: &[&str]) -> Value {
        let out = self.cli(args);
        assert!(out.status.success(), "{}", message(&out));
        serde_json::from_slice(&out.stdout).unwrap_or_else(|_| panic!("{}", message(&out)))
    }
    fn run(&self, x: Value) -> Value {
        self.success(&[FLAG, &x.to_string()])
    }
    /// A mono 16-bit PCM file whose samples are a known integer ramp.
    fn pcm16(&self, name: &str, frames: usize) -> PathBuf {
        let samples: Vec<i16> = (0..frames)
            .map(|i| (i as i32 * 37 - 4000) as i16)
            .collect();
        let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
        self.write(name, &wave64(0x0001, 1, 16, &data, None, false))
    }
}
impl Drop for Files {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn message(output: &Output) -> String {
    format!(
        "{} {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

/// Read back one RIFF WAVE file: its rate, channel count, format code, bit
/// depth and decoded samples. The importer writes float WAV, but the reader
/// also handles the integer codes so a fixture can be checked either way.
fn read_wav(path: &Path) -> (u32, u16, u16, u16, Vec<f32>) {
    let bytes = fs::read(path).unwrap();
    assert_eq!(&bytes[..4], b"RIFF", "{} is not a RIFF file", path.display());
    assert_eq!(&bytes[8..12], b"WAVE");
    let (mut rate, mut channels, mut code, mut bits, mut payload) = (0u32, 0u16, 0u16, 0u16, Vec::new());
    let mut at = 12usize;
    while at + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        match &bytes[at..at + 4] {
            b"fmt " => {
                code = u16::from_le_bytes(bytes[at + 8..at + 10].try_into().unwrap());
                channels = u16::from_le_bytes(bytes[at + 10..at + 12].try_into().unwrap());
                rate = u32::from_le_bytes(bytes[at + 12..at + 16].try_into().unwrap());
                bits = u16::from_le_bytes(bytes[at + 22..at + 24].try_into().unwrap());
            }
            b"data" => payload = bytes[at + 8..at + 8 + size].to_vec(),
            _ => {}
        }
        at += 8 + size + (size & 1);
    }
    let samples = match (code, bits) {
        (3, 32) => payload
            .chunks_exact(4)
            .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .collect(),
        (1, 16) => payload
            .chunks_exact(2)
            .map(|s| f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.)
            .collect(),
        (other, depth) => panic!("unsupported WAV format {other} at {depth} bits"),
    };
    (rate, channels, code, bits, samples)
}

/// Expand one mu-law byte the way G.711 defines it, independently of the
/// importer so the delivered samples can be checked against the source.
fn ulaw_to_i16(u_val: u8) -> i16 {
    const BIAS: i32 = 0x84;
    let u_val = !u_val;
    let mut t = (i32::from(u_val & 0x0F) << 3) + BIAS;
    t <<= (u_val & 0x70) >> 4;
    if u_val & 0x80 != 0 {
        (BIAS - t) as i16
    } else {
        (t - BIAS) as i16
    }
}

/// Expand one A-law byte the way G.711 defines it.
fn alaw_to_i16(a_val: u8) -> i16 {
    let a_val = a_val ^ 0x55;
    let quant = i32::from(a_val & 0x0F) << 4;
    let seg = (a_val & 0x70) >> 4;
    let t = match seg {
        0 => quant + 8,
        1 => quant + 0x108,
        seg => (quant + 0x108) << (seg - 1),
    };
    if a_val & 0x80 != 0 {
        t as i16
    } else {
        -t as i16
    }
}

/// One optional chunk's body, used to check the chunk inventory.
const JUNK_BODY: &[u8] = b"Sony Wave64 optional payload";

#[test]
fn probe_reports_the_guid_chunk_layout_and_inventories_optional_chunks() {
    let f = Files::new();
    let frames = 512usize;
    let data: Vec<u8> = (0..frames).flat_map(|i| (i as i16).to_le_bytes()).collect();
    let src = f.write(
        "layout.w64",
        &wave64(0x0001, 1, 16, &data, Some(frames as u64), true),
    );
    let r = f.run(json!({"action":"probe","source":src}));
    assert_eq!(r["action"], "probe");
    assert_eq!(r["container"], "wave64");
    assert_eq!(r["encoding"], "pcm_s16le");
    assert_eq!(r["format_tag"], 1);
    assert_eq!(r["channels"], 1);
    assert_eq!(r["sample_rate"], RATE);
    assert_eq!(r["bit_depth"], 16);
    assert_eq!(r["frames"], frames);
    assert_eq!(r["fact_frames"], frames);
    assert_eq!(r["data_bytes"], frames as u64 * 2);
    assert_eq!(r["file_size"], fs::metadata(&src).unwrap().len());
    let chunks = r["chunks"].as_array().unwrap();
    assert_eq!(chunks.len(), 1, "{chunks:?}");
    assert_eq!(chunks[0][0], "junk");
    assert_eq!(chunks[0][1], 24 + JUNK_BODY.len() as u64);
}

#[test]
fn every_defined_encoding_converts_and_keeps_its_sample_values() {
    let f = Files::new();
    let frames = 256usize;

    // 8-bit PCM is unsigned, so a known ramp must survive byte for byte.
    let eight: Vec<u8> = (0..frames).map(|i| (i * 3 + 11) as u8).collect();
    let src = f.write("pcm8.w64", &wave64(0x0001, 1, 8, &eight, None, false));
    let r = f.run(json!({"source":src,"output":f.file("pcm8.wav"),"workers":2}));
    assert_eq!(r["encoding"], "pcm_u8");
    assert_eq!(r["frames"], frames);
    assert_eq!(r["bit_depth"], 8);
    let (_, _, _, _, got) = read_wav(&f.file("pcm8.wav"));
    assert_eq!(got.len(), frames);
    for (i, value) in got.iter().enumerate() {
        let expected = f64::from(eight[i]) / 128. - 1.;
        assert!((f64::from(*value) - expected).abs() < 1e-6, "frame {i}");
    }

    // 16-bit integer PCM keeps its exact values.
    let sixteen: Vec<u8> = (0..frames)
        .flat_map(|i| ((i as i32 * 131 - 9000) as i16).to_le_bytes())
        .collect();
    let src = f.write("pcm16.w64", &wave64(0x0001, 1, 16, &sixteen, None, false));
    f.run(json!({"source":src,"output":f.file("pcm16.wav")}));
    let (_, _, _, _, got) = read_wav(&f.file("pcm16.wav"));
    for (i, value) in got.iter().enumerate() {
        let expected = i16::from_le_bytes([sixteen[i * 2], sixteen[i * 2 + 1]]);
        assert!(
            (f64::from(*value) - f64::from(expected) / 32768.).abs() < 1e-6,
            "frame {i}"
        );
    }

    // 24-bit integer PCM keeps its sign and full range.
    let twentyfour: Vec<u8> = (0..frames)
        .flat_map(|i| {
            let v = i as i32 * 4096 - 8_388_608;
            vec![(v & 0xff) as u8, ((v >> 8) & 0xff) as u8, ((v >> 16) as u8)]
        })
        .collect();
    let src = f.write("pcm24.w64", &wave64(0x0001, 1, 24, &twentyfour, None, false));
    f.run(json!({"source":src,"output":f.file("pcm24.wav")}));
    let (_, _, _, _, got) = read_wav(&f.file("pcm24.wav"));
    for (i, value) in got.iter().enumerate() {
        let raw = i32::from_le_bytes([
            twentyfour[i * 3],
            twentyfour[i * 3 + 1],
            twentyfour[i * 3 + 2],
            0,
        ]);
        let signed = if twentyfour[i * 3 + 2] & 0x80 != 0 {
            raw | !0xff_ffff
        } else {
            raw
        };
        let expected = f64::from(signed) / 8_388_608.;
        assert!((f64::from(*value) - expected).abs() < 1e-6, "frame {i}");
    }

    // 32-bit integer PCM keeps its full range.
    let thirtytwo: Vec<u8> = (0..frames)
        .flat_map(|i| (i as i32 * 8_388_607 - 1_000_000_000).to_le_bytes())
        .collect();
    let src = f.write("pcm32.w64", &wave64(0x0001, 1, 32, &thirtytwo, None, false));
    let r = f.run(json!({"source":src,"output":f.file("pcm32.wav")}));
    assert_eq!(r["bit_depth"], 32);
    let (_, _, _, _, got) = read_wav(&f.file("pcm32.wav"));
    for (i, value) in got.iter().enumerate() {
        let expected = i32::from_le_bytes([
            thirtytwo[i * 4],
            thirtytwo[i * 4 + 1],
            thirtytwo[i * 4 + 2],
            thirtytwo[i * 4 + 3],
        ]);
        assert!(
            (f64::from(*value) - f64::from(expected) / 2_147_483_648.).abs() < 1e-6,
            "frame {i}"
        );
    }

    // 64-bit float carries more precision than a 32-bit float can hold, and
    // the import keeps that precision instead of narrowing first.
    let float64: Vec<u8> = (0..frames)
        .flat_map(|i| (0.25f64 + f64::from(i as u32) * 1e-11).to_le_bytes())
        .collect();
    let src = f.write("float64.w64", &wave64(0x0003, 1, 64, &float64, None, false));
    let r = f.run(json!({"source":src,"output":f.file("float64.wav")}));
    assert_eq!(r["encoding"], "pcm_f64le");
    let (_, _, _, _, got) = read_wav(&f.file("float64.wav"));
    for (i, value) in got.iter().enumerate() {
        let expected = f64::from_le_bytes(float64[i * 8..i * 8 + 8].try_into().unwrap());
        assert!((f64::from(*value) - expected).abs() < 1e-6, "frame {i}");
    }

    // IEEE float keeps its exact bits.
    let float32: Vec<u8> = (0..frames)
        .flat_map(|i| (0.25f32 + (i as u32) as f32 * 1e-7).to_le_bytes())
        .collect();
    let src = f.write("float32.w64", &wave64(0x0003, 1, 32, &float32, None, false));
    let r = f.run(json!({"source":src,"output":f.file("float32.wav")}));
    assert_eq!(r["encoding"], "pcm_f32le");
    let (_, _, _, _, got) = read_wav(&f.file("float32.wav"));
    for (i, value) in got.iter().enumerate() {
        let expected = f32::from_le_bytes([
            float32[i * 4],
            float32[i * 4 + 1],
            float32[i * 4 + 2],
            float32[i * 4 + 3],
        ]);
        assert!((f64::from(*value) - f64::from(expected)).abs() < 1e-6, "frame {i}");
    }

    // G.711 mu-law and A-law both expand to the 16-bit levels G.711 defines.
    let ulaw: Vec<u8> = (0..frames).map(|i| (i * 7 + 0x11) as u8).collect();
    let src = f.write("ulaw.w64", &wave64(0x0007, 1, 8, &ulaw, None, false));
    let r = f.run(json!({"source":src,"output":f.file("ulaw.wav")}));
    assert_eq!(r["encoding"], "pcm_mulaw");
    let (_, _, _, _, got) = read_wav(&f.file("ulaw.wav"));
    assert_eq!(got.len(), frames);
    for (i, value) in got.iter().enumerate() {
        let expected = f64::from(ulaw_to_i16(ulaw[i])) / 32768.;
        assert!((f64::from(*value) - expected).abs() < 1e-6, "frame {i}");
    }
    let alaw: Vec<u8> = (0..frames).map(|i| (i * 11 + 0x2A) as u8).collect();
    let src = f.write("alaw.w64", &wave64(0x0006, 1, 8, &alaw, None, false));
    let r = f.run(json!({"source":src,"output":f.file("alaw.wav")}));
    assert_eq!(r["encoding"], "pcm_alaw");
    let (_, _, _, _, got) = read_wav(&f.file("alaw.wav"));
    for (i, value) in got.iter().enumerate() {
        let expected = f64::from(alaw_to_i16(alaw[i])) / 32768.;
        assert!((f64::from(*value) - expected).abs() < 1e-6, "frame {i}");
    }
}

#[test]
fn an_extensible_header_and_stereo_geometry_are_resolved_from_the_subformat() {
    let f = Files::new();
    let frames = 200usize;
    let mut body = fmt_body(0xfffe, 2, 16);
    // An EXTENSIBLE body: the size of what follows, the valid bit count, the
    // channel mask, then the subformat GUID whose first two words carry the
    // real format tag.
    body.extend_from_slice(&22u16.to_le_bytes());
    body.extend_from_slice(&16u16.to_le_bytes());
    body.extend_from_slice(&0xfff8u32.to_le_bytes());
    body.extend_from_slice(&0x0001u16.to_le_bytes());
    body.extend_from_slice(&[
        0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
    ]);
    let fmt = chunk(&GUID_FMT, &body);
    let mut data = Vec::new();
    for i in 0..frames {
        data.extend_from_slice(&((i as i32 * 97) as i16).to_le_bytes());
        data.extend_from_slice(&((i as i32 * 151 + 300) as i16).to_le_bytes());
    }
    let data_chunk = chunk(&GUID_DATA, &data);
    let inner = 16 + fmt.len() + data_chunk.len();
    let mut file = Vec::new();
    file.extend_from_slice(&GUID_RIFF);
    file.extend_from_slice(&((24 + inner) as u64).to_le_bytes());
    file.extend_from_slice(&GUID_WAVE);
    file.extend_from_slice(&fmt);
    file.extend_from_slice(&data_chunk);
    let src = f.write("extensible.w64", &file);

    let r = f.run(json!({"action":"probe","source":src}));
    assert_eq!(r["format_tag"], 0xfffe);
    assert_eq!(r["encoding"], "pcm_s16le");
    assert_eq!(r["channels"], 2);
    assert_eq!(r["bit_depth"], 16);

    let r = f.run(json!({"source":src,"output":f.file("extensible.wav")}));
    assert_eq!(r["channels"], 2);
    let (rate, channels, _, _, samples) = read_wav(&f.file("extensible.wav"));
    assert_eq!((rate, channels), (RATE, 2));
    assert_eq!(samples.len(), frames * 2);
    for i in 0..frames {
        assert!((samples[2 * i] - f32::from((i as i32 * 97) as i16) / 32768.).abs() < 1e-6);
        assert!(
            (samples[2 * i + 1] - f32::from((i as i32 * 151 + 300) as i16) / 32768.).abs() < 1e-6
        );
    }
}

#[test]
fn malformed_truncated_and_unsupported_files_are_reported_as_scoped_errors() {
    let f = Files::new();
    let good = f.pcm16("good.w64", 128);
    let good_bytes = fs::read(&good).unwrap();
    let frames = 128usize;
    let data: Vec<u8> = (0..frames).flat_map(|i| (i as i16).to_le_bytes()).collect();

    // Truncated inside the chunk walk. The riff header is corrected to the
    // shortened length so the walker gets past the whole-file size check and
    // reaches the data chunk, which then runs off the end of the file.
    let mut truncated = good_bytes.clone();
    let short_len = good_bytes.len() - 40;
    truncated.truncate(short_len);
    truncated[16..24].copy_from_slice(&(short_len as u64).to_le_bytes());
    let truncated = f.write("truncated.w64", &truncated);
    // A riff header that claims more than the file carries.
    let mut overclaimed = good_bytes.clone();
    overclaimed[16..24].copy_from_slice(&((good_bytes.len() as u64) + 4096).to_le_bytes());
    let overclaimed = f.write("overclaimed.w64", &overclaimed);
    // A file whose first GUID is not the riff marker.
    let mut foreign = good_bytes.clone();
    foreign[..16].copy_from_slice(b"RIFF\0\0\0\0WAVEfmt ");
    let foreign = f.write("foreign.w64", &foreign);
    // No data chunk at all.
    let headerless = {
        let fmt = chunk(&GUID_FMT, &fmt_body(0x0001, 1, 16));
        let mut out = Vec::new();
        out.extend_from_slice(&GUID_RIFF);
        out.extend_from_slice(&((24 + 16 + fmt.len()) as u64).to_le_bytes());
        out.extend_from_slice(&GUID_WAVE);
        out.extend_from_slice(&fmt);
        out
    };
    let no_data = f.write("no-data.w64", &headerless);
    // A frame that is not a whole number of samples wide.
    let ragged = f.write("ragged.w64", &wave64(0x0001, 3, 16, &[0u8; 7], None, false));
    // A supported container tag the encoder does not define.
    let adpcm = f.write("adpcm.w64", &wave64(0x0002, 1, 4, &[0u8; 16], None, false));
    // A chunk size smaller than its own 24-byte header.
    let tiny = {
        let fmt = chunk(&GUID_FMT, &fmt_body(0x0001, 1, 16));
        let data_chunk = chunk(&GUID_DATA, &data);
        let mut out = Vec::new();
        out.extend_from_slice(&GUID_RIFF);
        out.extend_from_slice(&((24 + 16 + fmt.len() + data_chunk.len()) as u64).to_le_bytes());
        out.extend_from_slice(&GUID_WAVE);
        out.extend_from_slice(&fmt);
        out.extend_from_slice(&GUID_DATA);
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&data_chunk[24..]);
        out
    };
    let tiny = f.write("tiny.w64", &tiny);

    for (name, path, needle) in [
        ("truncated", truncated, "Truncated"),
        ("overclaimed", overclaimed, "exceeds"),
        ("foreign", foreign, "Not a Wave64"),
        ("no data chunk", no_data, "data chunk"),
        ("ragged frame", ragged, "frame"),
        ("unsupported tag", adpcm, "Unsupported Wave64 encoding"),
        ("tiny chunk", tiny, "size"),
    ] {
        let target = f.file(&format!("{name}.out.wav"));
        for action in ["probe", "convert"] {
            let request = json!({"action":action,"source":path,"output":target,"overwrite":true});
            let bad = f.cli(&[FLAG, &request.to_string()]);
            assert!(
                !bad.status.success(),
                "{name} must fail on {action}: {}",
                message(&bad)
            );
            let text = message(&bad).to_lowercase();
            assert!(
                text.contains(&needle.to_lowercase()),
                "{name} error must name {needle:?}: {}",
                message(&bad)
            );
        }
    }

    // A missing source and an unsupported action are both scoped refusals.
    for request in [
        json!({"action":"probe"}),
        json!({"action":"probe","source":f.file("missing.w64")}),
        json!({"action":"rename","source":good}),
        json!({"action":"","source":good}),
        json!({"source":good,"output":f.file("bad.out"),"format":"w64"}),
        json!({"source":good,"output":good}),
    ] {
        let bad = f.cli(&[FLAG, &request.to_string()]);
        assert!(!bad.status.success(), "unexpected success for {request}");
    }
}

#[test]
fn saved_controls_override_and_an_existing_output_is_protected() {
    let f = Files::new();
    let src = f.pcm16("source.w64", 300);
    let source_bytes = fs::read(&src).unwrap();
    let out = f.file("existing.wav");
    fs::write(&out, b"keep this output").unwrap();

    let saved = r#"wave64_import={"format":"flac","workers":3}"#;
    f.success(&["--settings-set", saved]);
    let value = f.success(&["--settings-get", OP]);
    let saved: Value = serde_json::from_str(value["value"].as_str().unwrap()).unwrap();
    assert_eq!(saved["format"], "flac");
    assert_eq!(saved["workers"], 3);
    for setting in [
        r#"{"source":"file"}"#,
        r#"{"output":"file"}"#,
        r#"{"action":"probe"}"#,
        r#"{"overwrite":true}"#,
        r#"{"workers":-1}"#,
        r#"{"format":"w64"}"#,
        r#"{"unused":1}"#,
    ] {
        let bad = f.cli(&["--settings-set", &format!("{OP}={setting}")]);
        assert!(!bad.status.success(), "{}", message(&bad));
    }

    // Without overwrite the existing output is left untouched.
    let refused = f.cli(&[FLAG, &json!({"source":src,"output":out}).to_string()]);
    assert!(!refused.status.success(), "{}", message(&refused));
    assert_eq!(fs::read(&out).unwrap(), b"keep this output");

    // The saved format and worker count both apply to a conversion.
    let r = f.run(json!({"source":src,"output":f.file("saved.flac"),"overwrite":true}));
    assert_eq!(r["format"], "flac");
    assert_eq!(r["workers"], 3);
    assert_eq!(r["container"], "wave64");
    assert_eq!(r["encoding"], "pcm_s16le");
    assert_eq!(r["frames"], 300);
    assert_eq!(r["channels"], 1);
    assert_eq!(r["sample_rate"], RATE);
    assert!(fs::read(&f.file("saved.flac")).unwrap().starts_with(b"fLaC"));
    assert_eq!(fs::read(&src).unwrap(), source_bytes);
    assert!(fs::read_dir(&f.0)
        .unwrap()
        .all(|e| !e.unwrap().file_name().to_string_lossy().starts_with(".wave64")));

    // An explicit request overrides the saved format and the saved workers.
    let r = f.run(json!({
        "source":src,"output":f.file("override.wav"),
        "format":"wav","workers":1,"overwrite":true
    }));
    assert_eq!(r["format"], "wav");
    assert_eq!(r["workers"], 1);
    assert!(fs::read(&f.file("override.wav")).unwrap().starts_with(b"RIFF"));

    // A worker count is honoured but never exceeds the frame count, and zero
    // means every available core.
    let r = f.run(json!({"source":src,"output":f.file("capped.flac"),"workers":4096}));
    assert_eq!(r["workers"], 300);
    let cores = disc_library::memory_budget::host_cpu_cores();
    let r = f.run(json!({"source":src,"output":f.file("auto.flac")}));
    let workers = r["workers"].as_u64().unwrap();
    assert!(
        (1..=u64::try_from(cores).unwrap()).contains(&workers),
        "auto workers {workers} on {cores} cores"
    );
}

#[test]
fn served_rpc_matches_the_cli_surface_and_refuses_bad_input() {
    let f = Files::new();
    let src = f.pcm16("served.w64", 400);
    let output = f.file("served.wav");
    fs::write(&output, b"original").unwrap();
    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);

    let list = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap();
    // The served schema is the operation contract wrapper: the top level is
    // deliberately open, and each alternative carries the real requirement,
    // so `source` must be required on both the direct and the wrapped form.
    let schema = &tool["inputSchema"];
    let props = &schema["properties"];
    assert_eq!(schema["required"], json!([]));
    assert_eq!(schema["additionalProperties"], false);
    for required in [
        schema["oneOf"][0]["required"].as_array().unwrap(),
        schema["oneOf"][1]["properties"]["input"]["anyOf"][0]["required"]
            .as_array()
            .unwrap(),
    ] {
        assert!(required.contains(&json!("source")), "{required:?}");
    }
    assert!(props.get("workers").unwrap().get("maximum").is_none());
    for choice in ["probe", "convert"] {
        assert!(tool["inputSchema"]["properties"]["action"]["enum"]
            .as_array()
            .unwrap()
            .contains(&json!(choice)));
    }

    // Every field the operations widget declares is reachable over the RPC.
    let widget: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    for field in widget["controls"][OP]["fields"].as_array().unwrap() {
        let key = field.as_str().unwrap().split(':').next().unwrap();
        assert!(props[key].is_object(), "{key}");
    }

    for args in [
        json!({"output":output}),
        json!({"source":f.file("missing.w64"),"output":output}),
        json!({"source":src,"output":output,"format":"w64"}),
        json!({"source":src,"output":output,"workers":-2}),
        json!({"source":src,"output":output,"action":"rename"}),
    ] {
        let refused =
            movie_rpc::rpc_call(port, &key, "tools/call", json!({"name":OP,"arguments":args}));
        assert_eq!(refused["isError"], true, "{refused}");
    }
    assert_eq!(fs::read(&output).unwrap(), b"original");

    // A probe and a conversion both answer over the RPC.
    let probe = movie_rpc::tool_call(port, &key, OP, json!({"source":src,"action":"probe"}));
    assert_eq!(probe["container"], "wave64");
    assert_eq!(probe["frames"], 400);
    let r = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source":src,"output":output,"overwrite":true,"workers":2}),
    );
    assert_eq!(r["action"], "convert");
    assert_eq!(r["workers"], 2);
    let (_, _, _, _, samples) = read_wav(&output);
    assert_eq!(samples.len(), 400);
    for (i, value) in samples.iter().enumerate() {
        let expected = f32::from((i as i32 * 37 - 4000) as i16) / 32768.;
        assert!((f64::from(*value) - f64::from(expected)).abs() < 1e-6, "frame {i}");
    }
}