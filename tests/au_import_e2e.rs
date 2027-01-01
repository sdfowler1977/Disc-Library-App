//! Exercise the shipped CLI and the served RPC with Sun/NeXT AU sources.
//! Every G.711 / linear PCM / float encoding is imported through the real
//! binary, and the delivered samples, reports and refusals are examined
//! independently of the operation implementation.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::{au, flac};
use disc_library::media_pipeline::mp4;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const OP: &str = "au_import";
const FLAG: &str = "--au-import";
const RATE: u32 = 22050;

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "au-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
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
    fn write_au(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.file(name);
        fs::write(&path, bytes).unwrap();
        path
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

/// Build a whole Sun/NeXT AU file: the 24-byte big-endian header, the
/// NUL-terminated annotation block and the interleaved payload.
fn au_file(encoding: u32, rate: u32, channels: usize, payload: &[u8], annotation: &[u8]) -> Vec<u8> {
    let header_size = 24 + annotation.len();
    let mut out = Vec::with_capacity(header_size + payload.len());
    out.extend_from_slice(b".snd");
    out.extend_from_slice(&(header_size as u32).to_be_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_be_bytes());
    out.extend_from_slice(&encoding.to_be_bytes());
    out.extend_from_slice(&rate.to_be_bytes());
    out.extend_from_slice(&(channels as u32).to_be_bytes());
    out.extend_from_slice(annotation);
    out.extend_from_slice(payload);
    out
}
fn be_i16(samples: &[i16]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_be_bytes()).collect()
}
fn be_i24(samples: &[i32]) -> Vec<u8> {
    let mut out = Vec::new();
    for &v in samples {
        out.extend_from_slice(&[(v >> 16) as u8, (v >> 8) as u8, v as u8]);
    }
    out
}
fn be_i32(samples: &[i32]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_be_bytes()).collect()
}
fn be_f32(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_be_bytes()).collect()
}
fn be_f64(samples: &[f64]) -> Vec<u8> {
    samples.iter().flat_map(|v| v.to_be_bytes()).collect()
}

/// Independent 256-entry ITU-T G.711 Table 1a/1b A-law to 16-bit signed linear
/// PCM reference table (indexed by encoded byte 0x00..=0xFF). Stored as an
/// explicit table rather than mirroring the decoder's bit formula so polarity
/// or segment regressions are caught directly.
const G711_ALAW_REFERENCE: [i16; 256] = [
    -5504, -5248, -6016, -5760, -4480, -4224, -4992, -4736,
    -7552, -7296, -8064, -7808, -6528, -6272, -7040, -6784,
    -2752, -2624, -3008, -2880, -2240, -2112, -2496, -2368,
    -3776, -3648, -4032, -3904, -3264, -3136, -3520, -3392,
    -22016, -20992, -24064, -23040, -17920, -16896, -19968, -18944,
    -30208, -29184, -32256, -31232, -26112, -25088, -28160, -27136,
    -11008, -10496, -12032, -11520, -8960, -8448, -9984, -9472,
    -15104, -14592, -16128, -15616, -13056, -12544, -14080, -13568,
    -344, -328, -376, -360, -280, -264, -312, -296,
    -472, -456, -504, -488, -408, -392, -440, -424,
    -88, -72, -120, -104, -24, -8, -56, -40,
    -216, -200, -248, -232, -152, -136, -184, -168,
    -1376, -1312, -1504, -1440, -1120, -1056, -1248, -1184,
    -1888, -1824, -2016, -1952, -1632, -1568, -1760, -1696,
    -688, -656, -752, -720, -560, -528, -624, -592,
    -944, -912, -1008, -976, -816, -784, -880, -848,
    5504, 5248, 6016, 5760, 4480, 4224, 4992, 4736,
    7552, 7296, 8064, 7808, 6528, 6272, 7040, 6784,
    2752, 2624, 3008, 2880, 2240, 2112, 2496, 2368,
    3776, 3648, 4032, 3904, 3264, 3136, 3520, 3392,
    22016, 20992, 24064, 23040, 17920, 16896, 19968, 18944,
    30208, 29184, 32256, 31232, 26112, 25088, 28160, 27136,
    11008, 10496, 12032, 11520, 8960, 8448, 9984, 9472,
    15104, 14592, 16128, 15616, 13056, 12544, 14080, 13568,
    344, 328, 376, 360, 280, 264, 312, 296,
    472, 456, 504, 488, 408, 392, 440, 424,
    88, 72, 120, 104, 24, 8, 56, 40,
    216, 200, 248, 232, 152, 136, 184, 168,
    1376, 1312, 1504, 1440, 1120, 1056, 1248, 1184,
    1888, 1824, 2016, 1952, 1632, 1568, 1760, 1696,
    688, 656, 752, 720, 560, 528, 624, 592,
    944, 912, 1008, 976, 816, 784, 880, 848,
];

/// Reference ITU-T G.711 mu-law expansion (Table 2a/2b).
fn ref_ulaw(u: u8) -> i16 {
    let u = !u;
    let sign = (u & 0x80) != 0;
    let exponent = ((u >> 4) & 0x07) as i32;
    let mantissa = (u & 0x0F) as i32;
    let sample = (((mantissa << 3) + 0x84) << exponent) - 0x84;
    let sample = sample.clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    if sign {
        (sample as i16).wrapping_neg()
    } else {
        sample as i16
    }
}

/// Read back a written WAV: the import path always delivers IEEE float, so
/// the header walk asserts that and returns the declared rate and channels.
fn wav_f32(wave: &[u8]) -> (u32, u16, Vec<f32>) {
    assert_eq!(&wave[0..4], b"RIFF");
    assert_eq!(&wave[8..12], b"WAVE");
    let mut pos = 12;
    let mut rate = 0;
    let mut channels = 0;
    let mut bits = 0;
    let mut code = 0;
    let mut data: &[u8] = &[];
    while pos + 8 <= wave.len() {
        let id = &wave[pos..pos + 4];
        let len = u32::from_le_bytes(wave[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wave[pos + 8..pos + 8 + len];
        if id == b"fmt " {
            code = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            data = body;
        }
        pos += 8 + len + (len & 1);
    }
    assert_eq!(code, 3, "the delivered WAV is not IEEE float");
    assert_eq!(bits, 32);
    let samples = data
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes(chunk.try_into().unwrap()))
        .collect();
    (rate, channels, samples)
}

/// Read back a WAV delivered by `--convert` (16-bit signed linear PCM or 32-bit
/// IEEE float) and return integer 16-bit linear samples.
fn wav_i16(wave: &[u8]) -> (u32, u16, Vec<i16>) {
    assert_eq!(&wave[0..4], b"RIFF");
    assert_eq!(&wave[8..12], b"WAVE");
    let mut pos = 12;
    let mut rate = 0;
    let mut channels = 0;
    let mut bits = 0;
    let mut code = 0;
    let mut data: &[u8] = &[];
    while pos + 8 <= wave.len() {
        let id = &wave[pos..pos + 4];
        let len = u32::from_le_bytes(wave[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &wave[pos + 8..pos + 8 + len];
        if id == b"fmt " {
            code = u16::from_le_bytes([body[0], body[1]]);
            channels = u16::from_le_bytes([body[2], body[3]]);
            rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
            bits = u16::from_le_bytes([body[14], body[15]]);
        } else if id == b"data" {
            data = body;
        }
        pos += 8 + len + (len & 1);
    }
    let samples = match (code, bits) {
        (1, 16) => data
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect(),
        (3, 32) => data
            .chunks_exact(4)
            .map(|c| (f32::from_le_bytes(c.try_into().unwrap()) * 32768.0).round() as i16)
            .collect(),
        _ => panic!("unexpected WAV format code={code} bits={bits}"),
    };
    (rate, channels, samples)
}

#[test]
fn every_encoding_imports_preserving_rate_channels_and_fidelity() {
    let f = Files::new();
    // Landmark G.711 values from ITU-T G.711 Tables 1a/1b (A-law) and 2a/2b (mu-law).
    assert_eq!(ref_ulaw(0xFF), 0);
    assert_eq!(ref_ulaw(0x80), 32124);
    assert_eq!(ref_ulaw(0x00), -32124);
    assert_eq!(G711_ALAW_REFERENCE[0x00], -5504);
    assert_eq!(G711_ALAW_REFERENCE[0x80], 5504);
    assert_eq!(G711_ALAW_REFERENCE[0x55], -8);
    assert_eq!(G711_ALAW_REFERENCE[0xD5], 8);
    assert_eq!(G711_ALAW_REFERENCE[0x2A], -32256);
    assert_eq!(G711_ALAW_REFERENCE[0xAA], 32256);
    assert_eq!(G711_ALAW_REFERENCE[0x7F], -848);
    assert_eq!(G711_ALAW_REFERENCE[0xFF], 848);

    let companded: Vec<u8> = vec![0xFF, 0x80, 0x00, 0x7F, 0x55, 0xD5, 0xAA, 0x2A, 0x01, 0xFE];
    let pcm16: Vec<i16> = vec![-32768, 32767, 0, 12345, -1, 25343];
    let pcm24: Vec<i32> = vec![-8388608, 8388607, 0, 1234567, -1, 8388606];
    let pcm32: Vec<i32> = vec![i32::MIN, i32::MAX, 0, 123456789, -1, -2147483647];
    let float32: Vec<f32> = vec![0.5, -0.25, 0.0, -1.0, 1.0, 0.123456789];
    let float64: Vec<f64> = vec![0.5, -0.25, 0.1234567890123456789, -1.0, 1.0];

    // (label, encoding, channels, payload, expected samples, encoding name,
    //  bit depth, float)
    let cases: Vec<(&str, u32, usize, Vec<u8>, Vec<f32>, &'static str, u16, bool)> = vec![
        (
            "mu-law",
            1,
            1,
            companded.clone(),
            companded
                .iter()
                .map(|&b| f32::from(ref_ulaw(b)) / 32768.0)
                .collect(),
            "8-bit ISDN mu-law",
            16,
            false,
        ),
        (
            "a-law",
            27,
            1,
            companded.clone(),
            companded
                .iter()
                .map(|&b| f32::from(G711_ALAW_REFERENCE[usize::from(b)]) / 32768.0)
                .collect(),
            "8-bit ISDN A-law",
            16,
            false,
        ),
        (
            "pcm8",
            2,
            1,
            vec![0x00, 0x80, 0xFF, 0x7F, 0x01, 0x40],
            vec![0x00, 0x80, 0xFF, 0x7F, 0x01, 0x40]
                .iter()
                .map(|&b| f32::from(b as i8) / 128.0)
                .collect(),
            "8-bit signed linear PCM",
            8,
            false,
        ),
        (
            "pcm16",
            3,
            1,
            be_i16(&pcm16),
            pcm16.iter().map(|&v| f32::from(v) / 32768.0).collect(),
            "16-bit signed big-endian linear PCM",
            16,
            false,
        ),
        (
            "pcm16-stereo",
            3,
            2,
            be_i16(&[100, -200, 300, 400, -32768, 32767]),
            [100f32, -200.0, 300.0, 400.0, -32768.0, 32767.0]
                .iter()
                .map(|&v| v / 32768.0)
                .collect(),
            "16-bit signed big-endian linear PCM",
            16,
            false,
        ),
        (
            "pcm24",
            4,
            1,
            be_i24(&pcm24),
            pcm24
                .iter()
                .map(|&v| (f64::from(v) / 8_388_608.0) as f32)
                .collect(),
            "24-bit signed big-endian linear PCM",
            24,
            false,
        ),
        (
            "pcm32",
            5,
            1,
            be_i32(&pcm32),
            pcm32
                .iter()
                .map(|&v| (f64::from(v) / 2_147_483_648.0) as f32)
                .collect(),
            "32-bit signed big-endian linear PCM",
            32,
            false,
        ),
        (
            "float32",
            6,
            1,
            be_f32(&float32),
            float32.clone(),
            "32-bit big-endian IEEE float",
            32,
            true,
        ),
        (
            "float64",
            7,
            1,
            be_f64(&float64),
            float64.iter().map(|&v| v as f32).collect(),
            "64-bit big-endian IEEE float",
            64,
            true,
        ),
    ];

    for (index, (label, encoding, channels, payload, expected, enc_name, bits, float)) in
        cases.iter().enumerate()
    {
        // Alternate the file extension: detection must follow the content.
        let name = if index % 2 == 0 {
            format!("enc{index}.au")
        } else {
            format!("enc{index}.snd")
        };
        let src = f.write_au(&name, &au_file(*encoding, RATE, *channels, payload, b"title=Unit Tone\0"));
        let out = f.file(&format!("enc{index}.wav"));
        let r = f.run(json!({"source": src, "output": out}));
        assert_eq!(r["operation"], OP, "{label}");
        assert_eq!(r["sample_rate"], RATE, "{label}");
        assert_eq!(r["channels"], *channels, "{label}");
        assert_eq!(r["frames"], expected.len() / *channels, "{label}");
        assert_eq!(r["encoding"], *enc_name, "{label}");
        assert_eq!(r["bit_depth"], *bits, "{label}");
        assert_eq!(r["float"], *float, "{label}");
        assert_eq!(r["audio_tracks"], 1, "{label}");
        assert_eq!(r["format"], "wav", "{label}");
        assert_eq!(r["annotation"], "title=Unit Tone", "{label}");
        let duration = r["duration_seconds"].as_f64().unwrap();
        assert!(
            (duration - (expected.len() / *channels) as f64 / f64::from(RATE)).abs() < 1e-9,
            "{label} duration {duration}"
        );
        let (rate, delivered_channels, samples) = wav_f32(&fs::read(&out).unwrap());
        assert_eq!(rate, RATE, "{label}");
        assert_eq!(delivered_channels as usize, *channels, "{label}");
        assert_eq!(samples, *expected, "{label}");
        assert_eq!(
            r["bytes"].as_u64().unwrap() as usize,
            fs::metadata(&out).unwrap().len() as usize,
            "{label} reported size"
        );
    }
}

#[test]
fn annotation_titles_reach_the_output_and_detection_ignores_extensions() {
    let f = Files::new();
    let payload = be_i16(&[1000, -2000, 3000, 0]);
    let bytes = au_file(3, RATE, 1, &payload, b"title=NeXT Demo\0artist=Demo Artist\0");
    for name in ["tone.au", "tone.snd", "misleading.wav"] {
        let src = f.write_au(name, &bytes);
        let out = f.file(&format!("{name}.out.wav"));
        let r = f.run(json!({"source": src, "output": out}));
        assert_eq!(r["annotation"], "title=NeXT Demo artist=Demo Artist", "{name}");
        assert_eq!(r["frames"], 4, "{name}");
    }
    // The annotation title becomes the delivered track name in a container
    // that carries names.
    let src = f.write_au("named.au", &bytes);
    let dst = f.file("named.m4a");
    let r = f.run(json!({"source": src, "output": dst}));
    assert_eq!(r["format"], "m4a");
    let tracks = mp4::read_tracks(&dst).unwrap();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].name, "NeXT Demo");
}

#[test]
fn malformed_truncated_and_non_au_inputs_are_scope_errors() {
    let f = Files::new();
    let good = au_file(3, RATE, 1, &be_i16(&[1, 2, 3, 4]), b"");
    // A declared data size beyond the bytes actually present.
    let mut truncated = good.clone();
    let declared = u32::try_from(be_i16(&[1, 2, 3, 4]).len() + 100).unwrap();
    truncated[8..12].copy_from_slice(&declared.to_be_bytes());
    // An odd payload for 16-bit mono is not a whole number of frames.
    let malformed = au_file(3, RATE, 1, &[0, 1, 2, 3, 4], b"");
    let zero_channels = au_file(3, RATE, 0, &be_i16(&[1]), b"");
    let zero_rate = au_file(3, 0, 1, &be_i16(&[1]), b"");
    let adpcm = au_file(23, RATE, 1, &[0; 8], b"");
    let empty = au_file(3, RATE, 1, &[], b"");
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (b"RIFF\0\0\0\0WAVE".to_vec(), "not a Sun/NeXT AU file"),
        (b"just some text, definitely not audio".to_vec(), "not a Sun/NeXT AU file"),
        (b".snd".to_vec(), "header is truncated"),
        (truncated, "truncated"),
        (malformed, "malformed"),
        (zero_channels, "0 channels"),
        (zero_rate, "0 Hz"),
        (adpcm, "Unsupported AU encoding"),
        (empty, "no audio samples"),
    ];
    for (index, (bytes, needle)) in cases.iter().enumerate() {
        let src = f.write_au(&format!("bad{index}.au"), bytes);
        let out = f.file(&format!("bad{index}.wav"));
        let bad = f.cli(&[FLAG, &json!({"source": src, "output": out}).to_string()]);
        assert!(!bad.status.success(), "{needle}: unexpected success");
        let msg = message(&bad);
        assert!(msg.contains(needle), "{needle} missing from {msg}");
        assert!(!out.exists(), "{needle}: an output was written anyway");
    }
    // A Sun/NeXT AU file carries a single audio track.
    let src = f.write_au("track.au", &good);
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": f.file("track.wav"), "track": 1}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("does not exist"), "{}", message(&bad));
    // An existing output is protected unless overwrite is requested.
    let out = f.file("collision.wav");
    fs::write(&out, b"keep").unwrap();
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": out}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("already exists"), "{}", message(&bad));
    assert_eq!(fs::read(&out).unwrap(), b"keep");
    // The output must differ from the source. With an existing file the
    // collision is reported first; with overwrite the self-replacement is
    // refused as a distinct scoped error.
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": src}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("already exists"), "{}", message(&bad));
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": src, "overwrite": true}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("differ"), "{}", message(&bad));
    // A missing source is a scoped error too.
    let bad = f.cli(&[FLAG, &json!({"source": f.file("missing.au"), "output": f.file("missing.wav")}).to_string()]);
    assert!(!bad.status.success());
    assert!(!f.file("missing.wav").exists());
}

#[test]
fn served_rpc_lists_au_import_honors_workers_and_refuses_bad_input() {
    let f = Files::new();
    let values = [1000i16, -2000, 3000, -4000, 5000, 0];
    let src = f.write_au(
        "rpc.au",
        &au_file(3, RATE, 1, &be_i16(&values), b"title=Served\0"),
    );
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
    let props = &tool["inputSchema"]["properties"];
    assert!(props.get("workers").unwrap().get("maximum").is_none());
    let modes = props["resource_mode"]["enum"].as_array().unwrap();
    for mode in ["auto", "standard", "performance", "yolo"] {
        assert!(modes.contains(&json!(mode)), "missing mode {mode}");
    }
    // Every published editor field is a schema property.
    let widget: Value =
        serde_json::from_str(include_str!("../design/widgets/widget.disc-library.operations.dzv3"))
            .unwrap();
    for field in widget["controls"][OP]["fields"].as_array().unwrap() {
        let key = field.as_str().unwrap().split(':').next().unwrap();
        assert!(props[key].is_object(), "{key}");
    }
    for args in [
        json!({"source": f.file("missing.au"), "output": output}),
        json!({"source": src, "output": output, "overwrite": true, "track": 2}),
        json!({"source": src, "output": output, "overwrite": true, "resource_mode": "turbo"}),
    ] {
        let refused =
            movie_rpc::rpc_call(port, &key, "tools/call", json!({"name": OP, "arguments": args}));
        assert_eq!(refused["isError"], true, "{refused}");
        assert_eq!(fs::read(&output).unwrap(), b"original");
    }
    let r = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source": src, "output": output, "overwrite": true, "workers": 2,
        "resource_mode": "yolo"}),
    );
    assert_eq!(r["workers"], 2);
    let used = r["workers_used"].as_u64().unwrap();
    assert!(used >= 1 && used <= 2, "workers_used {used}");
    assert_eq!(r["resource_mode"], "yolo");
    assert_eq!(r["format"], "wav");
    assert_eq!(r["frames"], 6);
    assert_eq!(r["annotation"], "title=Served");
    let (_, channels, samples) = wav_f32(&fs::read(&output).unwrap());
    assert_eq!(channels, 1);
    assert_eq!(
        samples,
        values.iter().map(|&v| f32::from(v) / 32768.0).collect::<Vec<f32>>()
    );
}

#[test]
fn saved_defaults_apply_and_explicit_requests_win() {
    let f = Files::new();
    let payload = be_i16(&[1000, -2000, 3000, -4000]);
    let src = f.write_au("saved.au", &au_file(3, RATE, 1, &payload, b""));
    f.success(&["--settings-set", r#"au_import={"workers":3}"#]);
    let value = f.success(&["--settings-get", OP]);
    let saved: Value = serde_json::from_str(value["value"].as_str().unwrap()).unwrap();
    assert_eq!(saved["workers"], 3);
    for bad in [
        r#"{"source":"file"}"#,
        r#"{"output":"file"}"#,
        r#"{"unused":1}"#,
        r#"{"resource_mode":"turbo"}"#,
        r#"{"format":"nope"}"#,
        r#"{"bitrate_kbps":-1}"#,
        r#"{"workers":-2}"#,
        r#"{"overwrite":"yes"}"#,
    ] {
        let refused = f.cli(&["--settings-set", &format!("{OP}={bad}")]);
        assert!(!refused.status.success(), "{bad} unexpectedly accepted");
    }
    // The saved workers apply when the request omits them.
    let r = f.run(json!({"source": src, "output": f.file("saved-out.wav")}));
    assert_eq!(r["workers"], 3);
    // An explicit request wins over the saved default.
    let r = f.run(json!({"source": src, "output": f.file("explicit-out.wav"), "workers": 7}));
    assert_eq!(r["workers"], 7);
    let used = r["workers_used"].as_u64().unwrap();
    assert!(used >= 1 && used <= 4, "workers_used {used}");
}

#[test]
fn multicore_default_overwrite_protection_and_deterministic_output() {
    let f = Files::new();
    let frames = 48000;
    let payload: Vec<i16> = (0..frames)
        .map(|i| ((i as i32 * 37) % 20000 - 10000) as i16)
        .collect();
    let src = f.write_au("big.au", &au_file(3, RATE, 1, &be_i16(&payload), b""));
    let out = f.file("det.wav");
    let r = f.run(json!({"source": src, "output": &out}));
    assert_eq!(r["workers"], disc_library::memory_budget::host_cpu_cores());
    let workers = r["workers"].as_u64().unwrap();
    let used = r["workers_used"].as_u64().unwrap();
    assert!(used >= 1 && used <= workers, "workers_used {used} of {workers}");
    assert_eq!(r["frames"], frames);
    let first = fs::read(&out).unwrap();
    // A second run without overwrite is refused and leaves the file untouched.
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": out}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("already exists"));
    assert_eq!(fs::read(&out).unwrap(), first);
    // Overwrite replaces it with a bit-identical file: the frame-aligned
    // parallel decode is deterministic.
    let r2 = f.run(json!({"source": src, "output": out, "overwrite": true}));
    assert!(r2["workers_used"].as_u64().unwrap() >= 1);
    assert_eq!(fs::read(&out).unwrap(), first);
    // A single-worker run produces the identical file.
    let single = f.file("single.wav");
    let r3 = f.run(json!({"source": src, "output": single, "workers": 1}));
    assert_eq!(r3["workers"], 1);
    assert_eq!(r3["workers_used"], 1);
    assert_eq!(fs::read(&single).unwrap(), first);
}

#[test]
fn converts_to_other_output_formats_and_refuses_conflicts() {
    let f = Files::new();
    let payload: Vec<i16> = (0..8000).map(|i| ((i as i32 * 971) % 30000 - 15000) as i16).collect();
    let src = f.write_au("fmt.au", &au_file(3, RATE, 1, &be_i16(&payload), b""));
    // FLAC round-trips the rate, channels and frame count.
    let r = f.run(json!({"source": src, "output": f.file("out.flac")}));
    assert_eq!(r["format"], "flac");
    let got = flac::decode_flac(&fs::read(f.file("out.flac")).unwrap()).unwrap();
    assert_eq!(got.sample_rate, RATE);
    assert_eq!(got.channels, 1);
    assert_eq!(got.frames(), 8000);
    // AIFF writes.
    let r = f.run(json!({"source": src, "output": f.file("out.aiff")}));
    assert_eq!(r["format"], "aiff");
    assert!(fs::metadata(f.file("out.aiff")).unwrap().len() > 44);
    // MP3 with an explicit discrete bitrate.
    let r = f.run(json!({"source": src, "output": f.file("out.mp3"), "bitrate_kbps": 128}));
    assert_eq!(r["format"], "mp3");
    assert!(fs::metadata(f.file("out.mp3")).unwrap().len() > 0);
    // An explicit format that contradicts the output extension is refused.
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": f.file("x.wav"), "format": "mp3"}).to_string()]);
    assert!(!bad.status.success());
    assert!(
        message(&bad).contains("does not match output extension"),
        "{}",
        message(&bad)
    );
    // A format outside the published enum is refused by the schema.
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": f.file("y.wav"), "format": "mkv"}).to_string()]);
    assert!(!bad.status.success());
    // An out-of-range bitrate is refused.
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": f.file("z.mp3"), "bitrate_kbps": 5000}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("bitrate_kbps"), "{}", message(&bad));
}

#[test]
fn operations_widget_declares_au_import() {
    let widget: Value =
        serde_json::from_str(include_str!("../design/widgets/widget.disc-library.operations.dzv3"))
            .unwrap();
    let control = &widget["controls"][OP];
    assert!(control["label"].as_str().unwrap().contains("AU"));
    let fields: Vec<&str> = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|field| field.as_str().unwrap().split(':').next().unwrap())
        .collect();
    for key in [
        "source",
        "output",
        "track",
        "format",
        "bitrate_kbps",
        "workers",
        "resource_mode",
        "overwrite",
    ] {
        assert!(fields.contains(&key), "missing {key}");
    }
    let resource = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|field| field.as_str().unwrap().starts_with("resource_mode:"))
        .unwrap()
        .as_str()
        .unwrap();
    for mode in ["auto", "standard", "performance", "yolo"] {
        assert!(resource.contains(mode), "missing mode {mode}");
    }
    let format = control["fields"]
        .as_array()
        .unwrap()
        .iter()
        .find(|field| field.as_str().unwrap().starts_with("format:"))
        .unwrap()
        .as_str()
        .unwrap();
    for codec in ["wav", "flac", "mp3", "ogg"] {
        assert!(format.contains(codec), "missing format {codec}");
    }
}

#[test]
fn a_law_all_256_bytes_match_g711_across_library_cli_convert_and_rpc() {
    let f = Files::new();
    let payload: Vec<u8> = (0u8..=255u8).collect();
    let au_bytes = au_file(27, 8_000, 1, &payload, b"");
    let expected_f32: Vec<f32> = G711_ALAW_REFERENCE
        .iter()
        .map(|&v| f32::from(v) / 32768.0)
        .collect();

    // 1. Library decoder path (used by src/audio_io.rs).
    let track = au::decode(&au_bytes).unwrap();
    assert_eq!(track.sample_rate, 8_000);
    assert_eq!(track.channels, 1);
    assert_eq!(track.samples, expected_f32);

    let src = f.write_au("alaw-256.au", &au_bytes);

    // 2. CLI `--au-import` path.
    let cli_out = f.file("alaw-cli.wav");
    let report = f.run(json!({"source": src, "output": cli_out}));
    assert_eq!(report["encoding"], "8-bit ISDN A-law");
    assert_eq!(report["bit_depth"], 16);
    assert_eq!(report["frames"], 256);
    let (rate, channels, samples) = wav_f32(&fs::read(&cli_out).unwrap());
    assert_eq!(rate, 8_000);
    assert_eq!(channels, 1);
    assert_eq!(samples, expected_f32);

    // 3. CLI `--convert` path.
    let convert_out = f.file("alaw-convert.wav");
    let conv = f.cli(&[
        "--convert",
        src.to_str().unwrap(),
        convert_out.to_str().unwrap(),
    ]);
    assert!(conv.status.success(), "{}", message(&conv));
    let (c_rate, c_channels, c_samples) = wav_i16(&fs::read(&convert_out).unwrap());
    assert_eq!(c_rate, 8_000);
    assert_eq!(c_channels, 1);
    assert_eq!(c_samples, G711_ALAW_REFERENCE);

    // 4. Served RPC `tools/call au_import` path.
    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);
    let rpc_out = f.file("alaw-rpc.wav");
    let rpc_report = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source": src, "output": rpc_out}),
    );
    assert_eq!(rpc_report["encoding"], "8-bit ISDN A-law");
    assert_eq!(rpc_report["frames"], 256);
    let (r_rate, r_channels, r_samples) = wav_f32(&fs::read(&rpc_out).unwrap());
    assert_eq!(r_rate, 8_000);
    assert_eq!(r_channels, 1);
    assert_eq!(r_samples, expected_f32);
}
