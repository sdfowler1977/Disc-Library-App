//! Exercise the shipped command and loopback server with synthetic IRCAM
//! sound files. The tests examine the delivered samples, the scoped failures
//! and the served RPC surface independently.
#[path = "support/movie_rpc.rs"]
mod movie_rpc;

use disc_library::audio_codecs::ircam::{self, HEADER_SIZE};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

const RATE: u32 = 44_100;
const FRAMES: usize = 1_000;
const CHANNELS: usize = 2;
const OP: &str = "ircam_audio_import";
const FLAG: &str = "--ircam-audio-import";

const PCM16: u32 = 0x0000_0002;
const FLOAT: u32 = 0x0000_0004;
const ALAW: u32 = 0x0001_0001;
const ULAW: u32 = 0x0002_0001;
const PCM32: u32 = 0x0004_0004;

struct Files(PathBuf);
impl Files {
    fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "ircam-{}-{}",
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

/// One synthetic IRCAM sound file: the masked marker pair, the three header
/// fields in the file's endianness, then the sample data.
fn build_sf(
    big: bool,
    encoding_code: u32,
    sample_rate: f32,
    channels: u32,
    data: &[u8],
) -> Vec<u8> {
    let mut head = vec![0u8; HEADER_SIZE];
    if big {
        head[0] = 0x64;
        head[1] = 0xA3;
        head[2] = 0x02;
        head[3] = 0x00;
    } else {
        head[0] = 0x00;
        head[1] = 0x03;
        head[2] = 0xA3;
        head[3] = 0x64;
    }
    let rate = sample_rate.to_bits();
    head[4..8].copy_from_slice(&if big {
        rate.to_be_bytes()
    } else {
        rate.to_le_bytes()
    });
    head[8..12].copy_from_slice(&if big {
        channels.to_be_bytes()
    } else {
        channels.to_le_bytes()
    });
    head[12..16].copy_from_slice(&if big {
        encoding_code.to_be_bytes()
    } else {
        encoding_code.to_le_bytes()
    });
    head.extend_from_slice(data);
    head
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
fn pcm32_bytes() -> Vec<u8> {
    let mut data = Vec::new();
    for i in 0..FRAMES * CHANNELS {
        let i = i as i64;
        let value = ((i * 991) % 2_000_001 - 1_000_000) as i32;
        data.extend_from_slice(&value.to_le_bytes());
    }
    data
}
fn compand_bytes(step: usize, salt: usize) -> Vec<u8> {
    (0..FRAMES * CHANNELS)
        .map(|i| ((i * step + salt) % 251) as u8)
        .collect()
}
fn float_values() -> Vec<f32> {
    (0..FRAMES * CHANNELS)
        .map(|i| ((i % 97) as f32 - 48.0) / 96.0)
        .collect()
}
fn float_bytes() -> Vec<u8> {
    let mut data = Vec::new();
    for value in float_values() {
        data.extend_from_slice(&value.to_le_bytes());
    }
    data
}

/// Parse a RIFF/WAVE file written by the library's WAV writer.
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

fn write_pcm16_sf(f: &Files, name: &str, big: bool) -> PathBuf {
    let source = f.file(name);
    fs::write(
        &source,
        build_sf(big, PCM16, RATE as f32, CHANNELS as u32, &pcm16_bytes(big)),
    )
    .unwrap();
    source
}

#[test]
fn command_imports_big_endian_pcm16_and_writes_verified_float_wav() {
    let f = Files::new();
    let source = write_pcm16_sf(&f, "field.sf", true);
    let output = f.file("field.wav");
    let r = f.run(json!({"source": source, "output": output}));
    assert_eq!(r["operation"], OP);
    assert_eq!(r["source"], source.to_str().unwrap());
    assert_eq!(r["output"], output.to_str().unwrap());
    assert_eq!(r["format"], "wav");
    assert_eq!(r["encoding"], "16-bit PCM");
    assert_eq!(r["endianness"], "big");
    assert_eq!(r["sample_rate"], RATE);
    assert_eq!(r["channels"], CHANNELS);
    assert_eq!(r["frames"], FRAMES);
    assert_eq!(
        r["duration_ms"],
        ((FRAMES as f64 / RATE as f64) * 1000.0).round() as u64
    );
    assert_eq!(r["audio_tracks"], 1);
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
        .filter(|e| {
            e.file_name()
                .to_string_lossy()
                .starts_with(".ircam-import-")
        })
        .collect();
    assert!(leftovers.is_empty(), "staging leftovers: {leftovers:?}");
}

#[test]
fn command_detects_little_endian_encodings_and_applies_gain_trim() {
    let f = Files::new();
    let source = f.file("float.sf");
    fs::write(
        &source,
        build_sf(false, FLOAT, RATE as f32, CHANNELS as u32, &float_bytes()),
    )
    .unwrap();
    let output = f.file("float.wav");
    let r = f.run(json!({"source": source, "output": output}));
    assert_eq!(r["encoding"], "32-bit float");
    assert_eq!(r["endianness"], "little");
    let (_, _, _, samples) = wave_f32(&output);
    assert_eq!(samples, float_values());

    let trimmed = f.file("gain.wav");
    let r = f.run(json!({"source": source, "output": trimmed, "gain_db": 6}));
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

    // The telephony and wide-integer encodings match the in-memory decoder
    // sample for sample.
    for (code, label, bytes) in [
        (ULAW, "mu-law", compand_bytes(31, 7)),
        (ALAW, "A-law", compand_bytes(53, 11)),
        (PCM32, "32-bit PCM", pcm32_bytes()),
    ] {
        let src = f.file(&format!("{label}.sf"));
        fs::write(
            &src,
            build_sf(false, code, RATE as f32, CHANNELS as u32, &bytes),
        )
        .unwrap();
        let out = f.file(&format!("{label}.wav"));
        let r = f.run(json!({"source": src, "output": out}));
        assert_eq!(r["encoding"], label);
        assert_eq!(r["frames"], FRAMES);
        let truth = ircam::decode_ircam(&fs::read(&src).unwrap()).unwrap();
        let (_, _, _, samples) = wave_f32(&out);
        assert_eq!(samples, truth.samples);
    }
}

#[test]
fn command_refuses_non_ircam_sources_and_scoped_header_failures() {
    let f = Files::new();
    let output = f.file("refused.wav");

    // A non-IRCAM source is refused before any decoding, and the output
    // directory stays untouched.
    let plain = f.file("plain.wav");
    fs::write(&plain, b"RIFF\0\0\0\0WAVEfmt ").unwrap();
    let bad = f.cli(&[
        FLAG,
        &json!({"source": plain, "output": output}).to_string(),
    ]);
    assert!(!bad.status.success());
    let refusal = message(&bad);
    assert!(
        refusal.contains("Source is not an IRCAM sound file"),
        "{refusal}"
    );
    assert!(!output.exists());

    // A partial frame past the last complete frame is scoped as truncation.
    let mut truncated = build_sf(true, PCM16, RATE as f32, 2, &pcm16_bytes(true));
    truncated.truncate(truncated.len() - 2);
    let src = f.file("truncated.sf");
    fs::write(&src, truncated).unwrap();
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": output}).to_string()]);
    assert!(!bad.status.success());
    assert!(
        message(&bad).contains("truncated sample data"),
        "{}",
        message(&bad)
    );

    // An encoding code outside the supported set is scoped too.
    let src = f.file("unknown.sf");
    fs::write(
        &src,
        build_sf(true, 0xDEAD_BEEF, RATE as f32, 2, &pcm16_bytes(true)),
    )
    .unwrap();
    let bad = f.cli(&[FLAG, &json!({"source": src, "output": output}).to_string()]);
    assert!(!bad.status.success());
    assert!(
        message(&bad).contains("unknown sample encoding 0xDEADBEEF"),
        "{}",
        message(&bad)
    );

    // The request-shape failures stay scoped as well.
    let source = write_pcm16_sf(&f, "scoped.sf", false);
    for (args, expected) in [
        (
            json!({"output": output}),
            "Missing source (ircam_audio_import.source)",
        ),
        (
            json!({"source": source}),
            "Missing output (ircam_audio_import.output)",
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
            json!({"source": f.file("missing.sf"), "output": output}),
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
    let source = write_pcm16_sf(&f, "workers.sf", true);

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
    let bad = f.cli(&[
        FLAG,
        &json!({"source": source, "output": second}).to_string(),
    ]);
    assert!(!bad.status.success());
    assert!(message(&bad).contains("Output already exists"));
    assert_eq!(fs::read(&second).unwrap(), b"original");
    let r = f.run(json!({"source": source, "output": second, "overwrite": true}));
    assert_eq!(r["frames"], FRAMES);
    assert_ne!(fs::read(&second).unwrap(), b"original");

    // The output may not alias the source. The alias only reaches that guard
    // once the path resolves to a supported output format, so the aliased
    // source carries a `.wav` name.
    let alias = write_pcm16_sf(&f, "alias.wav", true);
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
    let source = write_pcm16_sf(&f, "saved.sf", true);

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
        r#"ircam_audio_import={"gain_db":6,"workers":2,"resource_mode":"performance"}"#,
    ]);
    let r = f.run(json!({"source": source, "output": f.file("saved.wav")}));
    assert_eq!(r["gain_db"], 6.0);
    assert_eq!(r["workers"], 2);
    assert_eq!(r["resource_mode"], "performance");

    // Paths travel with the request; ranges, formats and unknown keys do not
    // survive the saved-defaults validation.
    for bad in [
        r#"{"source":"field.sf"}"#,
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
fn convert_pipeline_reads_ircam_sources() {
    let f = Files::new();
    let source = write_pcm16_sf(&f, "convert.sf", true);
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
    let source = write_pcm16_sf(&f, "served.sf", true);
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
        assert!(
            props[field].is_object(),
            "{field} is missing from the schema"
        );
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

    // A non-IRCAM source is refused over the RPC as well.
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
fn library_search_indexes_ircam_files_as_audio_with_actual_codecs() {
    let f = Files::new();
    let lib_root = f.file("library");
    fs::create_dir_all(&lib_root).unwrap();

    let cases = [
        (
            "tone-be-pcm16.sf",
            true,
            PCM16,
            48_000.0f32,
            2u32,
            pcm16_bytes(true),
            "pcm",
        ),
        (
            "tone-le-pcm32.sf",
            false,
            PCM32,
            48_000.0f32,
            2u32,
            pcm32_bytes(),
            "pcm",
        ),
        (
            "tone-le-float.sf",
            false,
            FLOAT,
            48_000.0f32,
            2u32,
            float_bytes(),
            "pcm_float",
        ),
        (
            "tone-be-alaw.sf",
            true,
            ALAW,
            8_000.0f32,
            2u32,
            compand_bytes(53, 11),
            "aLaw",
        ),
        (
            "tone-le-ulaw.sf",
            false,
            ULAW,
            8_000.0f32,
            2u32,
            compand_bytes(31, 7),
            "uLaw",
        ),
    ];
    for (name, big, code, rate, ch, bytes, _) in &cases {
        fs::write(
            lib_root.join(name),
            build_sf(*big, *code, *rate, *ch, bytes),
        )
        .unwrap();
    }

    let indexed = f.success(&[
        "--library-search",
        &json!({"action": "index", "root": lib_root}).to_string(),
    ]);
    assert_eq!(indexed["documents"], cases.len(), "{indexed}");

    // Every IRCAM file appears under format="audio" with its real codec and no movie defaults.
    let audio_query = f.success(&[
        "--library-search",
        &json!({"action": "search", "root": lib_root, "format": "audio"}).to_string(),
    ]);
    let results = audio_query["results"]
        .as_array()
        .expect("audio search results");
    assert_eq!(results.len(), cases.len(), "{audio_query}");
    for (name, _, _, _, _, _, expected_codec) in &cases {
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

    // No IRCAM file is indexed as a movie.
    let movie_query = f.success(&[
        "--library-search",
        &json!({"action": "search", "root": lib_root, "format": "movie"}).to_string(),
    ]);
    assert_eq!(
        movie_query["results"].as_array().unwrap().len(),
        0,
        "{movie_query}"
    );

    // Codec filters find the matching IRCAM files.
    for (codec_filter, expected_name) in [
        ("pcm_float", "tone-le-float.sf"),
        ("alaw", "tone-be-alaw.sf"),
        ("ulaw", "tone-le-ulaw.sf"),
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
fn command_rounds_fractional_sample_rate_and_accepts_unbounded_finite_gain() {
    let f = Files::new();
    let source = f.file("fractional.sf");
    fs::write(
        &source,
        build_sf(true, PCM16, 44_100.5, CHANNELS as u32, &pcm16_bytes(true)),
    )
    .unwrap();
    let output = f.file("fractional.wav");
    let r = f.run(json!({"source": source, "output": output, "gain_db": -36.0}));
    assert_eq!(r["sample_rate"], 44_101);
    assert_eq!(r["gain_db"], -36.0);
    let (_, _, rate, _) = wave_f32(&output);
    assert_eq!(rate, 44_101);
}

#[test]
fn watch_folder_auto_convert_queues_and_converts_ircam_sources() {
    let f = Files::new();
    let inbox = f.file("inbox");
    let out_dir = f.file("delivered");
    fs::create_dir_all(&inbox).unwrap();
    fs::create_dir_all(&out_dir).unwrap();

    let source = inbox.join("field.sf");
    fs::write(
        &source,
        build_sf(true, PCM16, 48_000.0, CHANNELS as u32, &pcm16_bytes(true)),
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
