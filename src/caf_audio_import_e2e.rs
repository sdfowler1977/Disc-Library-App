//! Exercise the shipped command and loopback server with synthetic Core Audio
//! Format files. The tests examine the delivered samples, the scoped failures
//! and the served RPC surface independently, using pure-Rust CAF fixtures
//! built from the Core Audio Format Specification's chunk layouts.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::caf::{
    self, FLAG_IS_FLOAT, FLAG_IS_LITTLE_ENDIAN, FORMAT_AAC, FORMAT_ALAW, FORMAT_ALAC,
    FORMAT_LINEAR_PCM, FORMAT_MP3, FORMAT_MP4A, FORMAT_SOWT, FORMAT_TWOS, FORMAT_ULAW,
};
use disc_library::audio_codecs::{alac, mpeg_audio, PcmTrack};
use disc_library::audio_track_splitter::aac::{AacEncoder, AacPcmStream};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const RATE: u32 = 44_100;
const FRAMES: usize = 1_000;
const CHANNELS: usize = 2;
const OP: &str = "caf_audio_import";
const FLAG: &str = "--caf-audio-import";

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "caf-{}-{}",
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

/// One CAF chunk: the four-byte type, the big-endian 64-bit size, the body.
fn chunk(chunk_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(&(body.len() as i64).to_be_bytes());
    out.extend_from_slice(body);
    out
}

/// The 32-byte big-endian CAFAudioFormat description chunk.
fn desc(
    sample_rate: f64,
    format_id: [u8; 4],
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    channels: u32,
    bits: u32,
) -> Vec<u8> {
    let mut body = Vec::with_capacity(32);
    body.extend_from_slice(&sample_rate.to_be_bytes());
    body.extend_from_slice(&format_id);
    body.extend_from_slice(&format_flags.to_be_bytes());
    body.extend_from_slice(&bytes_per_packet.to_be_bytes());
    body.extend_from_slice(&frames_per_packet.to_be_bytes());
    body.extend_from_slice(&channels.to_be_bytes());
    body.extend_from_slice(&bits.to_be_bytes());
    chunk(b"desc", &body)
}

/// The Audio Data chunk: the 32-bit edit count followed by the audio bytes.
fn data_chunk(edit_count: u32, audio: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + audio.len());
    body.extend_from_slice(&edit_count.to_be_bytes());
    body.extend_from_slice(audio);
    chunk(b"data", &body)
}

/// Assembles a whole CAF file: the eight-byte file header, the description
/// chunk, any intermediate chunks, then the audio wrapped in the data chunk.
fn caf_file(desc_body: Vec<u8>, middle: &[Vec<u8>], data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&caf::MAGIC);
    out.extend_from_slice(&caf::CAF_VERSION.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes());
    out.extend_from_slice(&desc_body);
    for middle_chunk in middle {
        out.extend_from_slice(middle_chunk);
    }
    out.extend_from_slice(&data_chunk(0, data));
    out
}

/// Encodes a value as a specification variable-length integer: seven-bit
/// groups, most significant first, with the high bit set on every group but
/// the last.
fn vlq_encode(value: u64) -> Vec<u8> {
    let mut groups = Vec::new();
    let mut remaining = value;
    loop {
        groups.push((remaining & 0x7F) as u8);
        remaining >>= 7;
        if remaining == 0 {
            break;
        }
    }
    let last = groups.len() - 1;
    groups
        .into_iter()
        .rev()
        .enumerate()
        .map(|(index, group)| {
            if index == last {
                group
            } else {
                group | 0x80
            }
        })
        .collect()
}

/// The Packet Table chunk: the packet and valid-frame counts, the priming and
/// remainder frame counts, then one VLQ per packet size.
fn pakt_table(number_packets: i64, valid_frames: i64, packet_sizes: &[usize]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&number_packets.to_be_bytes());
    body.extend_from_slice(&valid_frames.to_be_bytes());
    body.extend_from_slice(&0i32.to_be_bytes());
    body.extend_from_slice(&0i32.to_be_bytes());
    for size in packet_sizes {
        body.extend_from_slice(&vlq_encode(*size as u64));
    }
    chunk(b"pakt", &body)
}

/// The Metadata Info chunk: the entry count, one identifier/offset record per
/// entry, then the NUL-terminated key and value strings the offsets point to.
fn info_chunk(entries: &[(&str, &str)]) -> Vec<u8> {
    let mut records = Vec::new();
    let mut strings = Vec::new();
    for (index, (key, value)) in entries.iter().enumerate() {
        records.extend_from_slice(&((index + 1) as u32).to_be_bytes());
        records.extend_from_slice(&(strings.len() as i64).to_be_bytes());
        strings.extend_from_slice(key.as_bytes());
        strings.push(0);
        strings.extend_from_slice(value.as_bytes());
        strings.push(0);
    }
    let mut body = Vec::new();
    body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    body.extend_from_slice(&records);
    body.extend_from_slice(&strings);
    chunk(b"info", &body)
}

/// The Magic Cookie chunk the way writers emit it for ALAC: the `frma` atom
/// naming `alac`, then the `alac` atom carrying the version and the specific
/// configuration cookie.
fn alac_kuki(cookie: &[u8]) -> Vec<u8> {
    let mut kuki = Vec::new();
    kuki.extend_from_slice(&(12u32).to_be_bytes());
    kuki.extend_from_slice(b"frma");
    kuki.extend_from_slice(b"alac");
    kuki.extend_from_slice(&((cookie.len() + 12) as u32).to_be_bytes());
    kuki.extend_from_slice(b"alac");
    kuki.extend_from_slice(&0u32.to_be_bytes());
    kuki.extend_from_slice(cookie);
    chunk(b"kuki", &kuki)
}

fn pcm16_values() -> Vec<i16> {
    (0..FRAMES * CHANNELS)
        .map(|i| {
            let i = i as i32;
            (((i * 37 + i / CHANNELS as i32) % 4001) - 2000) as i16
        })
        .collect()
}
fn pcm16_bytes(big: bool) -> Vec<u8> {
    let mut data = Vec::new();
    for value in pcm16_values() {
        data.extend_from_slice(&if big {
            value.to_be_bytes()
        } else {
            value.to_le_bytes()
        });
    }
    data
}
fn float_values() -> Vec<f32> {
    (0..FRAMES * CHANNELS)
        .map(|i| ((i % 97) as f32 - 48.0) / 96.0)
        .collect()
}
fn float32_le_bytes() -> Vec<u8> {
    let mut data = Vec::new();
    for value in float_values() {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data
}
fn compand_bytes(step: usize, salt: usize) -> Vec<u8> {
    (0..FRAMES * CHANNELS)
        .map(|i| ((i * step + salt) % 251) as u8)
        .collect()
}

/// Parses a RIFF/WAVE file written by the library's WAV writer.
fn wave(path: &Path) -> (u16, u16, u32, Vec<u8>) {
    let wave = fs::read(path).unwrap();
    assert_eq!(&wave[0..4], b"RIFF", "{} is not RIFF", path.display());
    assert_eq!(&wave[8..12], b"WAVE");
    let mut code = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut data: &[u8] = &[];
    let mut at = 12;
    while at + 8 <= wave.len() {
        let id = &wave[at..at + 4];
        let len = u32::from_le_bytes(wave[at + 4..at + 8].try_into().unwrap()) as usize;
        match id {
            b"fmt " => {
                code = u16::from_le_bytes(wave[at + 8..at + 10].try_into().unwrap());
                channels = u16::from_le_bytes(wave[at + 10..at + 12].try_into().unwrap());
                sample_rate = u32::from_le_bytes(wave[at + 12..at + 16].try_into().unwrap());
            }
            b"data" => data = &wave[at + 8..(at + 8 + len).min(wave.len())],
            _ => {}
        }
        at += 8 + len + (len & 1);
    }
    assert!(
        !data.is_empty(),
        "{} carries no sample data",
        path.display()
    );
    (code, channels, sample_rate, data.to_vec())
}
fn wave_f32(path: &Path) -> (u16, u16, u32, Vec<f32>) {
    let (code, channels, rate, data) = wave(path);
    assert_eq!(code, 3, "the library's WAV output is 32-bit float");
    (
        code,
        channels,
        rate,
        data.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}
fn wave_i16(path: &Path) -> (u16, u16, u32, Vec<i16>) {
    let (code, channels, rate, data) = wave(path);
    assert_eq!(code, 1, "the conversion target is 16-bit PCM");
    (
        code,
        channels,
        rate,
        data.chunks_exact(2)
            .map(|c| i16::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    )
}

fn write_caf(f: &Files, name: &str, bytes: &[u8]) -> PathBuf {
    let source = f.file(name);
    fs::write(&source, bytes).unwrap();
    source
}

fn pcm16_caf(big: bool) -> Vec<u8> {
    caf_file(
        desc(
            RATE as f64,
            FORMAT_LINEAR_PCM,
            if big { 0 } else { FLAG_IS_LITTLE_ENDIAN },
            4,
            1,
            CHANNELS as u32,
            16,
        ),
        &[],
        &pcm16_bytes(big),
    )
}
fn write_pcm16_caf(f: &Files, name: &str, big: bool) -> PathBuf {
    write_caf(f, name, &pcm16_caf(big))
}

#[test]
fn command_imports_little_endian_pcm16_and_writes_verified_float_wav() {
    let f = Files::new();
    let source = write_pcm16_caf(&f, "field.caf", false);
    let output = f.file("field.wav");
    let r = f.run(json!({"source": source, "output": output}));
    assert_eq!(r["operation"], OP);
    assert_eq!(r["source"], source.to_str().unwrap());
    assert_eq!(r["output"], output.to_str().unwrap());
    assert_eq!(r["format"], "wav");
    assert_eq!(r["encoding"], "linear PCM");
    assert_eq!(r["endianness"], "little");
    assert_eq!(r["sample_rate"], RATE);
    assert_eq!(r["channels"], CHANNELS);
    assert_eq!(r["frames"], FRAMES);
    assert_eq!(
        r["duration_ms"],
        ((FRAMES as f64 / RATE as f64) * 1000.0).round() as u64
    );
    assert_eq!(r["audio_tracks"], 1);
    assert_eq!(r["bit_depth"], 16);
    assert_eq!(r["float"], false);
    assert_eq!(r["gain_db"], 0.0);
    assert_eq!(r["bitrate_kbps"], 0);
    assert_eq!(r["requested_workers"], 0);
    assert!(r["workers"].as_u64().unwrap() >= 1);
    assert!(r["resource_mode"].is_string());
    assert!(r["elapsed_ms"].is_number());

    // The decoded samples arrive in the library's float WAV exactly: the
    // 16-bit values normalized by 32768, channel-interleaved in file order.
    let (code, channels, rate, samples) = wave_f32(&output);
    assert_eq!(code, 3);
    assert_eq!(channels, CHANNELS as u16);
    assert_eq!(rate, RATE);
    let expected: Vec<f32> = pcm16_values()
        .iter()
        .map(|&v| f32::from(v) / 32768.0)
        .collect();
    assert_eq!(samples, expected);
    // The staged sibling directory is gone once the file is published.
    let leftovers: Vec<_> = fs::read_dir(f.0.join("."))
        .unwrap()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().starts_with(".caf-import-"))
        .collect();
    assert!(leftovers.is_empty(), "staging leftovers: {leftovers:?}");
}

#[test]
fn command_detects_big_endian_float_and_telephony_and_applies_gain_trim() {
    let f = Files::new();

    // The big-endian 'twos' code reports its name and endianness, and its
    // samples match the in-memory decoder.
    let src = write_caf(
        &f,
        "be-twos.caf",
        &caf_file(
            desc(RATE as f64, FORMAT_TWOS, 0, 4, 1, CHANNELS as u32, 16),
            &[],
            &pcm16_bytes(true),
        ),
    );
    let out = f.file("be-twos.wav");
    let r = f.run(json!({"source": src, "output": out}));
    assert_eq!(r["encoding"], "16/24/32-bit signed big-endian linear PCM");
    assert_eq!(r["endianness"], "big");
    assert_eq!(r["frames"], FRAMES);
    let truth = caf::decode(&fs::read(&src).unwrap()).unwrap();
    let (_, _, _, samples) = wave_f32(&out);
    assert_eq!(samples, truth.samples);

    // The little-endian 'sowt' code does the same, with an explicit format.
    let src = write_caf(
        &f,
        "le-sowt.caf",
        &caf_file(
            desc(RATE as f64, FORMAT_SOWT, 0, 4, 1, CHANNELS as u32, 16),
            &[],
            &pcm16_bytes(false),
        ),
    );
    let out = f.file("le-sowt.wav");
    let r = f.run(json!({"source": src, "output": out, "format": "wav"}));
    assert_eq!(r["encoding"], "16/24/32-bit signed little-endian linear PCM");
    assert_eq!(r["endianness"], "little");
    let truth = caf::decode(&fs::read(&src).unwrap()).unwrap();
    let (_, _, _, samples) = wave_f32(&out);
    assert_eq!(samples, truth.samples);

    // The float flag reports the fidelity the samples carried, and the gain
    // trim scales them exactly.
    let src = write_caf(
        &f,
        "float.caf",
        &caf_file(
            desc(
                RATE as f64,
                FORMAT_LINEAR_PCM,
                FLAG_IS_FLOAT | FLAG_IS_LITTLE_ENDIAN,
                8,
                1,
                CHANNELS as u32,
                32,
            ),
            &[],
            &float32_le_bytes(),
        ),
    );
    let out = f.file("float.wav");
    let r = f.run(json!({"source": src, "output": out}));
    assert_eq!(r["encoding"], "linear PCM");
    assert_eq!(r["endianness"], "little");
    assert_eq!(r["bit_depth"], 32);
    assert_eq!(r["float"], true);
    let (_, _, _, samples) = wave_f32(&out);
    assert_eq!(samples, float_values());

    let trimmed = f.file("gain.wav");
    let r = f.run(json!({"source": src, "output": trimmed, "gain_db": 6}));
    assert_eq!(r["gain_db"], 6.0);
    let factor = 10f64.powf(6.0 / 20.0) as f32;
    let (_, _, _, samples) = wave_f32(&trimmed);
    for (got, want) in samples.iter().zip(&float_values()) {
        assert!(
            (got - want * factor).abs() < 1e-5,
            "{got} vs {}",
            want * factor
        );
    }

    // The G.711 telephony encodings match the in-memory decoder too.
    for (code, label, bytes) in [
        (FORMAT_ULAW, "8-bit ISDN mu-law", compand_bytes(31, 7)),
        (FORMAT_ALAW, "8-bit A-law", compand_bytes(53, 11)),
    ] {
        let src = write_caf(
            &f,
            &format!("{label}.caf"),
            &caf_file(desc(RATE as f64, code, 0, 2, 1, CHANNELS as u32, 8), &[], &bytes),
        );
        let out = f.file(&format!("{label}.wav"));
        let r = f.run(json!({"source": src, "output": out}));
        assert_eq!(r["encoding"], label);
        assert_eq!(r["frames"], FRAMES);
        let truth = caf::decode(&fs::read(&src).unwrap()).unwrap();
        let (_, _, _, samples) = wave_f32(&out);
        assert_eq!(samples, truth.samples);
    }
}

#[test]
fn command_refuses_non_caf_sources_and_scoped_failures() {
    let f = Files::new();
    let output = f.file("refused.wav");

    // A non-CAF source is refused before any decoding, and the output
    // directory stays untouched.
    let plain = f.file("plain.wav");
    fs::write(&plain, b"RIFF\0\0\0\0WAVEfmt ").unwrap();
    let bad = f.cli(&[FLAG, &json!({"source": plain, "output": output}).to_string()]);
    assert!(!bad.status.success());
    let refusal = message(&bad);
    assert!(
        refusal.contains("Source is not a Core Audio Format file"),
        "{refusal}"
    );
    assert!(!output.exists());

    // A partial frame past the last complete frame is scoped as truncation.
    let mut audio = pcm16_bytes(false);
    audio.truncate(audio.len() - 2);
    let src = write_caf(
        &f,
        "truncated.caf",
        &caf_file(
            desc(RATE as f64, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, CHANNELS as u32, 16),
            &[],
            &audio,
        ),
    );
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": output}).to_string()]);
    assert!(!bad.status.success());
    assert!(
        message(&bad).contains("mid frame"),
        "{}",
        message(&bad)
    );

    // An unsupported format code and a codec missing its configuration are
    // scoped errors naming the missing piece.
    let src = write_caf(
        &f,
        "ima4.caf",
        &caf_file(desc(RATE as f64, *b"ima4", 0, 0, 1, 1, 4), &[], &[0u8; 16]),
    );
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": output}).to_string()]);
    assert!(!bad.status.success());
    let failure = message(&bad);
    assert!(failure.contains("unsupported"), "{failure}");
    assert!(failure.contains("'ima4'"), "{failure}");

    let src = write_caf(
        &f,
        "aac-no-kuki.caf",
        &caf_file(desc(RATE as f64, FORMAT_AAC, 0, 0, 0, 1, 0), &[], &[0u8; 16]),
    );
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": output}).to_string()]);
    assert!(!bad.status.success());
    assert!(
        message(&bad).contains("AudioSpecificConfig"),
        "{}",
        message(&bad)
    );

    // The request-shape failures stay scoped as well.
    let source = write_pcm16_caf(&f, "scoped.caf", false);
    for (args, expected) in [
        (
            json!({"output": output}),
            "Missing source (caf_audio_import.source)",
        ),
        (
            json!({"source": source}),
            "Missing output (caf_audio_import.output)",
        ),
        (
            json!({"source": source, "output": output, "gain_db": 1000}),
            "gain_db must be finite",
        ),
        (
            json!({"source": source, "output": output, "bitrate_kbps": 192}),
            "Lossless output does not accept bitrate_kbps",
        ),
        (
            json!({"source": source, "output": output, "format": "flac"}),
            "does not match output extension",
        ),
        (
            json!({"source": f.file("missing.caf"), "output": output}),
            "Cannot read source",
        ),
    ] {
        let bad = f.cli(&[FLAG, &args.to_string()]);
        assert!(!bad.status.success(), "{args}");
        let message = message(&bad);
        assert!(
            message.contains(expected),
            "{expected} missing from {message}"
        );
    }
    assert!(!output.exists());
}

#[test]
fn command_honors_explicit_workers_and_protects_existing_outputs() {
    let f = Files::new();
    let source = write_pcm16_caf(&f, "workers.caf", false);

    // An explicit worker count is honored exactly.
    let r = f.run(json!({"source": source, "output": f.file("explicit.wav"), "workers": 3}));
    assert_eq!(r["workers"], 3);
    assert_eq!(r["requested_workers"], 3);

    // Zero workers under yolo takes every CPU core the host reports.
    let r = f.run(json!({
        "source": source, "output": f.file("yolo.wav"),
        "workers": 0, "resource_mode": "yolo"
    }));
    assert_eq!(r["workers"], disc_library::memory_budget::host_cpu_cores());
    assert_eq!(r["resource_mode"], "yolo");

    // An existing output is refused until overwrite is named, then replaced.
    let second = f.file("second.wav");
    fs::write(&second, b"original").unwrap();
    let bad = f.cli(&[FLAG, &json!({"source": source, "output": second}).to_string()]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("Output already exists"));
    assert_eq!(fs::read(&second).unwrap(), b"original");
    let r = f.run(json!({"source": source, "output": second, "overwrite": true}));
    assert_eq!(r["frames"], FRAMES);
    assert_ne!(fs::read(&second).unwrap(), b"original");

    // The output may not alias the source. The alias only reaches that guard
    // once the path resolves to a supported output format, so the aliased
    // source carries a `.wav` name.
    let alias = write_caf(&f, "alias.wav", &pcm16_caf(false));
    let bad = f.cli(&[
        FLAG,
        &json!({"source": alias, "output": alias, "overwrite": true}).to_string(),
    ]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("Output must differ from source"));
}

#[test]
fn saved_controls_fill_missing_fields_and_reject_paths_and_ranges() {
    let f = Files::new();
    let source = write_pcm16_caf(&f, "saved.caf", false);

    let value = f.success(&["--settings-get", OP]);
    let defaults: Value = serde_json::from_str(value["value"].as_str().unwrap()).unwrap();
    assert_eq!(defaults["format"], "auto");
    assert_eq!(defaults["bitrate_kbps"], 0);
    assert_eq!(defaults["gain_db"], 0);
    assert_eq!(defaults["workers"], 0);
    assert_eq!(defaults["resource_mode"], "auto");
    assert_eq!(defaults["overwrite"], false);

    f.success(&[
        "--settings-set",
        r#"caf_audio_import={"gain_db":6,"workers":2,"resource_mode":"performance"}"#,
    ]);
    let r = f.run(json!({"source": source, "output": f.file("saved.wav")}));
    assert_eq!(r["gain_db"], 6.0);
    assert_eq!(r["workers"], 2);
    assert_eq!(r["resource_mode"], "performance");

    // Paths travel with the request; ranges, formats and unknown keys do not
    // survive the saved-defaults validation.
    for bad in [
        r#"{"source":"field.caf"}"#,
        r#"{"output":"field.wav"}"#,
        r#"{"gain_db":1000}"#,
        r#"{"gain_db":"loud"}"#,
        r#"{"format":"mod"}"#,
        r#"{"resource_mode":"turbo"}"#,
        r#"{"unused":1}"#,
    ] {
        let set = f.cli(&["--settings-set", &format!("{OP}={bad}")]);
        assert!(!set.status.success(), "{bad}: {}", message(&set));
    }
}

#[test]
fn convert_pipeline_reads_caf_sources() {
    let f = Files::new();
    let source = write_pcm16_caf(&f, "convert.caf", false);
    let output = f.file("converted.wav");
    let run = f.cli(&[
        "--convert",
        source.to_str().unwrap(),
        output.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "{}", message(&run));
    // The shared conversion pipeline reaches the same 16-bit samples.
    let (code, channels, rate, values) = wave_i16(&output);
    assert_eq!(code, 1);
    assert_eq!(channels, CHANNELS as u16);
    assert_eq!(rate, RATE);
    assert_eq!(values, pcm16_values());
}

#[test]
fn served_rpc_imports_and_publishes_the_tool_schema() {
    let f = Files::new();
    let source = write_pcm16_caf(&f, "served.caf", false);
    let output = f.file("served.wav");
    movie_rpc::enable_mcp_settings(&f.0);
    let (_guard, port, key) = movie_rpc::start_serve(&f.0);

    // The served tool carries the operation's explicit schema, and every
    // widget field resolves to one of its properties.
    let list = movie_rpc::rpc_call(port, &key, "tools/list", json!({}));
    let tool = list["tools"]
        .as_array()
        .unwrap()
        .iter()
        .find(|t| t["name"] == OP)
        .unwrap_or_else(|| panic!("the tool list misses {OP}: {list}"));
    let props = &tool["inputSchema"]["properties"];
    for field in [
        "source",
        "output",
        "format",
        "bitrate_kbps",
        "gain_db",
        "workers",
        "resource_mode",
        "overwrite",
    ] {
        assert!(props[field].is_object(), "{field} is missing from the schema");
    }
    let widget: Value = serde_json::from_str(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let fields = widget["controls"][OP]["fields"].as_array().unwrap();
    assert!(!fields.is_empty());
    for field in fields {
        let key = field.as_str().unwrap().split(':').next().unwrap();
        assert!(props[key].is_object(), "{key}");
    }

    // A request without the source is refused and writes nothing.
    let refused = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name": OP, "arguments": {"output": output}}),
    );
    assert_eq!(refused["isError"], true, "{refused}");
    assert!(!output.exists());

    // A non-CAF source is refused over the RPC as well.
    let plain = f.file("plain.wav");
    fs::write(&plain, b"RIFF\0\0\0\0WAVEfmt ").unwrap();
    let refused = movie_rpc::rpc_call(
        port,
        &key,
        "tools/call",
        json!({"name": OP, "arguments": {"source": plain, "output": output}}),
    );
    assert_eq!(refused["isError"], true, "{refused}");

    let r = movie_rpc::tool_call(
        port,
        &key,
        OP,
        json!({"source": source, "output": output, "workers": 2, "gain_db": -6}),
    );
    assert_eq!(r["operation"], OP);
    assert_eq!(r["format"], "wav");
    assert_eq!(r["workers"], 2);
    assert_eq!(r["gain_db"], -6.0);
    let (_, _, _, samples) = wave_f32(&output);
    let factor = 10f64.powf(-6.0 / 20.0) as f32;
    for (got, want) in samples.iter().zip(&pcm16_values()) {
        let want = f32::from(*want) / 32768.0 * factor;
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
}

#[test]
fn library_search_indexes_caf_files_as_audio_with_actual_codecs() {
    let f = Files::new();
    let lib_root = f.file("library");
    fs::create_dir_all(&lib_root).unwrap();

    // The ALAC fixture: the in-house encoder's cookie and packets, wrapped in
    // the kuki atoms and the packet table the specification defines.
    let alac_track = PcmTrack::new(
        48_000,
        1,
        (0..1000usize)
            .map(|i| {
                let t = i as f64 / 48_000.0;
                0.35f32 * f32::sin(2.0 * std::f32::consts::PI * 440.0 * t as f32)
            })
            .collect(),
    );
    let (cookie, packets) = alac::encode_alac_packets(&alac_track).expect("encodes ALAC");
    let alac_sizes: Vec<usize> = packets.iter().map(|(bytes, _)| bytes.len()).collect();
    let mut alac_audio = Vec::new();
    for (bytes, _) in &packets {
        alac_audio.extend_from_slice(bytes);
    }

    let cases: [(&str, Vec<u8>, &str); 5] = [
        (
            "tone-le-pcm16.caf",
            caf_file(
                desc(48_000.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, 2, 16),
                &[],
                &pcm16_bytes(false),
            ),
            "pcm",
        ),
        (
            "tone-le-float.caf",
            caf_file(
                desc(
                    48_000.0,
                    FORMAT_LINEAR_PCM,
                    FLAG_IS_FLOAT | FLAG_IS_LITTLE_ENDIAN,
                    8,
                    1,
                    2,
                    32,
                ),
                &[],
                &float32_le_bytes(),
            ),
            "pcm_float",
        ),
        (
            "tone-ulaw.caf",
            caf_file(desc(8_000.0, FORMAT_ULAW, 0, 2, 1, 1, 8), &[], &compand_bytes(31, 7)),
            "uLaw",
        ),
        (
            "tone-alaw.caf",
            caf_file(desc(8_000.0, FORMAT_ALAW, 0, 2, 1, 1, 8), &[], &compand_bytes(53, 11)),
            "aLaw",
        ),
        (
            "tone-alac.caf",
            caf_file(
                desc(48_000.0, FORMAT_ALAC, 0, 0, 4096, 1, 0),
                &[
                    alac_kuki(&cookie),
                    pakt_table(packets.len() as i64, 1000, &alac_sizes),
                ],
                &alac_audio,
            ),
            "alac",
        ),
    ];
    for (name, bytes, _) in &cases {
        fs::write(lib_root.join(name), bytes).unwrap();
    }

    let indexed = f.success(&[
        "--library-search",
        &json!({"action": "index", "root": lib_root}).to_string(),
    ]);
    assert_eq!(indexed["documents"], cases.len(), "{indexed}");

    // Every CAF file appears under format="audio" with its real codec and no
    // movie defaults.
    let audio_query = f.success(&[
        "--library-search",
        &json!({"action": "search", "root": lib_root, "format": "audio"}).to_string(),
    ]);
    let results = audio_query["results"]
        .as_array()
        .expect("audio search results");
    assert_eq!(results.len(), cases.len(), "{audio_query}");
    for (name, _, expected_codec) in &cases {
        let doc = results
            .iter()
            .find(|item| item["path"].as_str().is_some_and(|p| p.ends_with(name)))
            .unwrap_or_else(|| panic!("{name} missing from audio query: {audio_query}"));
        assert_eq!(doc["format"], "audio", "{name}: {doc}");
        assert!(doc["resolution"].is_null(), "{name}: {doc}");
        let codecs: Vec<&str> = doc["codecs"]
            .as_array()
            .expect("codecs array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            codecs.contains(expected_codec),
            "{name} expected codec {expected_codec}, got {codecs:?}"
        );
        assert!(
            !codecs.contains(&"dv"),
            "{name} must not carry movie/dv codec: {codecs:?}"
        );
    }

    // No CAF file is indexed as a movie.
    let movie_query = f.success(&[
        "--library-search",
        &json!({"action": "search", "root": lib_root, "format": "movie"}).to_string(),
    ]);
    assert_eq!(
        movie_query["results"].as_array().unwrap().len(),
        0,
        "{movie_query}"
    );

    // Codec filters find the matching CAF files.
    for (codec_filter, expected_name) in [
        ("pcm_float", "tone-le-float.caf"),
        ("ulaw", "tone-ulaw.caf"),
        ("alaw", "tone-alaw.caf"),
        ("alac", "tone-alac.caf"),
    ] {
        let filtered = f.success(&[
            "--library-search",
            &json!({
                "action": "search",
                "root": lib_root,
                "format": "audio",
                "codec": codec_filter
            })
            .to_string(),
        ]);
        let hits = filtered["results"].as_array().unwrap();
        assert_eq!(hits.len(), 1, "{codec_filter}: {filtered}");
        assert!(
            hits[0]["path"].as_str().unwrap().ends_with(expected_name),
            "{codec_filter}: {filtered}"
        );
    }
}

#[test]
fn media_metadata_reads_caf_containers_and_info_chunks() {
    let f = Files::new();
    let info = info_chunk(&[
        ("title", "Café Étoile"),
        ("artist", "Harbor Light"),
        ("album", "Quiet Sessions"),
        ("track", "3/12"),
        ("genre", "Ambient"),
    ]);
    let source = write_caf(
        &f,
        "tagged.caf",
        &caf_file(
            desc(
                RATE as f64,
                FORMAT_LINEAR_PCM,
                FLAG_IS_LITTLE_ENDIAN,
                4,
                1,
                CHANNELS as u32,
                16,
            ),
            &[info],
            &pcm16_bytes(false),
        ),
    );

    let report = f.success(&["--media-metadata", &json!({"path": source}).to_string()]);
    assert_eq!(report["files_total"], 1, "{report}");
    assert_eq!(report["files_ok"], 1, "{report}");
    let row = &report["files"][0];
    assert_eq!(row["container"], "caf");
    assert_eq!(row["ok"], true, "{row}");
    // The Info chunk's strings reach the descriptive fields.
    assert_eq!(row["descriptive"]["title"], "Café Étoile");
    assert_eq!(row["descriptive"]["artist"], "Harbor Light");
    assert_eq!(row["descriptive"]["album"], "Quiet Sessions");
    assert_eq!(row["descriptive"]["track_number"], 3);
    assert_eq!(row["descriptive"]["track_total"], 12);
    assert_eq!(row["descriptive"]["genre"], "Ambient");
    let duration = row["technical"]["duration_seconds"]
        .as_f64()
        .expect("the caf duration");
    assert!(
        (duration - FRAMES as f64 / RATE as f64).abs() < 0.001,
        "{duration}"
    );
    let streams = row["streams"].as_array().expect("the caf streams");
    assert_eq!(streams.len(), 1);
    assert_eq!(streams[0]["kind"], "audio");
    assert_eq!(streams[0]["codec"], "pcm");
    assert_eq!(streams[0]["sample_rate_hz"], RATE);
    assert_eq!(streams[0]["channels"], CHANNELS);
}

#[test]
fn command_imports_alac_mp3_and_aac_through_the_in_house_decoders() {
    let f = Files::new();
    let rate = 44_100u32;
    let frames = 4_096usize;
    let tone: Vec<f32> = (0..frames)
        .map(|i| {
            let t = i as f64 / f64::from(rate);
            0.35f32 * f32::sin(2.0 * std::f32::consts::PI * 440.0 * t as f32)
        })
        .collect();
    let track = PcmTrack::new(rate, 1, tone.clone());

    // Apple Lossless: the encoder's cookie and packets travel in the kuki and
    // pakt chunks, and the import reproduces the in-memory decode exactly.
    let (cookie, packets) = alac::encode_alac_packets(&track).expect("encodes ALAC");
    let sizes: Vec<usize> = packets.iter().map(|(bytes, _)| bytes.len()).collect();
    let mut alac_audio = Vec::new();
    for (bytes, _) in &packets {
        alac_audio.extend_from_slice(bytes);
    }
    let src = write_caf(
        &f,
        "alac.caf",
        &caf_file(
            desc(f64::from(rate), FORMAT_ALAC, 0, 0, 4096, 1, 0),
            &[
                alac_kuki(&cookie),
                pakt_table(packets.len() as i64, frames as i64, &sizes),
            ],
            &alac_audio,
        ),
    );
    let out = f.file("alac.wav");
    let r = f.run(json!({"source": src, "output": out}));
    assert_eq!(r["encoding"], "Apple Lossless");
    assert_eq!(r["bit_depth"], 24);
    assert_eq!(r["float"], false);
    assert_eq!(r["channels"], 1);
    assert!(r["frames"].as_u64().unwrap() > 0);
    let truth = caf::decode(&fs::read(&src).unwrap()).unwrap();
    let (_, _, rate_out, samples) = wave_f32(&out);
    assert_eq!(rate_out, rate);
    assert_eq!(samples, truth.samples);

    // MPEG Layer III: the whole frame stream travels as one fixed-size packet.
    let stream = mpeg_audio::encode_mp3(&track, 128).expect("encodes MP3");
    let src = write_caf(
        &f,
        "mp3.caf",
        &caf_file(
            desc(
                f64::from(rate),
                FORMAT_MP3,
                0,
                stream.len() as u32,
                1,
                1,
                16,
            ),
            &[],
            &stream,
        ),
    );
    let out = f.file("mp3.wav");
    let r = f.run(json!({"source": src, "output": out}));
    assert_eq!(r["encoding"], "MPEG Layer III");
    assert_eq!(r["channels"], 1);
    let truth = caf::decode(&fs::read(&src).unwrap()).unwrap();
    let (_, _, _, samples) = wave_f32(&out);
    assert_eq!(samples, truth.samples);

    // AAC-LC: the AudioSpecificConfig travels in the kuki chunk and the
    // access units in the packet table.
    let pcm16: Vec<i16> = tone
        .iter()
        .map(|sample| (*sample * 32_767.0) as i16)
        .collect();
    let mut encoder = AacPcmStream::new(AacEncoder::new(rate, 1, 128));
    let mut access_units = encoder.push(&pcm16);
    access_units.extend(encoder.finish());
    assert!(!access_units.is_empty());
    let asc = [0x12u8, 0x08];
    let sizes: Vec<usize> = access_units.iter().map(|unit| unit.data.len()).collect();
    let mut aac_audio = Vec::new();
    for unit in &access_units {
        aac_audio.extend_from_slice(&unit.data);
    }
    let src = write_caf(
        &f,
        "aac.caf",
        &caf_file(
            desc(f64::from(rate), FORMAT_MP4A, 0, 0, 1024, 1, 0),
            &[chunk(b"kuki", &asc), pakt_table(access_units.len() as i64, frames as i64, &sizes)],
            &aac_audio,
        ),
    );
    let out = f.file("aac.wav");
    let r = f.run(json!({"source": src, "output": out}));
    assert_eq!(r["encoding"], "MPEG-4 AAC");
    assert_eq!(r["channels"], 1);
    let truth = caf::decode(&fs::read(&src).unwrap()).unwrap();
    let (_, _, _, samples) = wave_f32(&out);
    assert_eq!(samples, truth.samples);
}

#[test]
fn watch_folder_auto_convert_queues_and_converts_caf_sources() {
    let f = Files::new();
    let inbox = f.file("inbox");
    let out_dir = f.file("delivered");
    fs::create_dir_all(&inbox).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let source = inbox.join("field.caf");
    fs::write(
        &source,
        caf_file(
            desc(48_000.0, FORMAT_LINEAR_PCM, FLAG_IS_LITTLE_ENDIAN, 4, 1, 2, 16),
            &[],
            &pcm16_bytes(false),
        ),
    )
    .unwrap();

    let body = json!({
        "folders": [inbox],
        "output_dir": out_dir,
        "delivery_profile": "portable",
        "settle_ms": 0
    });
    let scanned = f.success(&["--watch-folder-auto-convert", "scan", &body.to_string()]);
    assert_eq!(scanned["counts"]["queued"], 1, "{scanned}");

    let ran = f.success(&["--watch-folder-auto-convert", "run", &body.to_string()]);
    assert_eq!(ran["counts"]["completed"], 1, "{ran}");

    let delivered = out_dir.join("field.m4a");
    assert!(delivered.is_file(), "expected {}", delivered.display());
    let bytes = fs::read(&delivered).unwrap();
    assert!(
        bytes.windows(4).any(|w| w == b"ftyp") && bytes.windows(4).any(|w| w == b"mp4a"),
        "expected valid AAC/M4A container at {}",
        delivered.display()
    );
}