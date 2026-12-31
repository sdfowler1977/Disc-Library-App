//! End-to-end ownership tests for the in-house Portable Voice Format (PVF)
//! import and decode path. Detection, decoding, classification and settings
//! assertions run in process against the library surfaces; conversion and RPC
//! assertions run the shipped binary over real PVF files through the CLI and
//! the --serve RPC. There are no mocks and no external programs beyond the
//! binary under test itself.
//!
//! The format reference is the mgetty / vgetty voice package (`voice/libpvf/`,
//! `voice/doc/Readme.pvftools`); see `src/audio_codecs/pvf.rs`.

use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

fn scratch(name: &str) -> PathBuf {
    let dir = Path::new("bloat/tmp").join(format!(
        "disc-pvf-{name}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn process(dir: &Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
    command.env("DISC_LIBRARY_DATA", dir);
    command
}

/// Run the binary and return its stdout; assert success.
fn cli_ok(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(
        output.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8_lossy(&output.stdout).into_owned()
}

/// Run the binary and return its stderr; assert failure.
fn cli_error(dir: &Path, args: &[&str]) -> String {
    let output = process(dir).args(args).output().unwrap();
    assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
    String::from_utf8_lossy(&output.stderr).into_owned()
}

/// A binary PVF file: version marker, header line and big-endian
/// interleaved samples.
fn pvf_binary(channels: u8, rate: u32, bits: u16, samples: &[i64]) -> Vec<u8> {
    let mut out = format!("PVF1\n{channels} {rate} {bits}\n").into_bytes();
    for &value in samples {
        match bits {
            8 => out.push(value as i8 as u8),
            16 => out.extend_from_slice(&(value as i16).to_be_bytes()),
            _ => out.extend_from_slice(&(value as i32).to_be_bytes()),
        }
    }
    out
}

/// An ASCII PVF file: version marker, header line and whitespace-separated
/// decimal samples.
fn pvf_ascii(rate: u32, bits: u16, samples: &str) -> Vec<u8> {
    let mut out = format!("PVF2\n1 {rate} {bits}\n").into_bytes();
    out.extend_from_slice(samples.as_bytes());
    out
}

/// A minimal 16-bit PCM WAV file, for the detection regression.
fn write_wav_i16(path: &Path, rate: u32, channels: u16, samples: &[i16]) {
    let bytes = (samples.len() * 2) as u32;
    let mut data = Vec::with_capacity(bytes as usize + 44);
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(bytes + 36).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes());
    data.extend_from_slice(&channels.to_le_bytes());
    data.extend_from_slice(&rate.to_le_bytes());
    data.extend_from_slice(&(rate * u32::from(channels) * 2).to_le_bytes());
    data.extend_from_slice(&(u16::from(channels) * 2).to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&bytes.to_le_bytes());
    for s in samples {
        data.extend_from_slice(&s.to_le_bytes());
    }
    fs::write(path, data).unwrap();
}

/// The bytes of one RIFF chunk.
fn wav_chunk(path: &Path, kind: &[u8; 4]) -> Vec<u8> {
    let bytes = fs::read(path).unwrap();
    assert!(bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE");
    let mut at = 12;
    while at + 8 <= bytes.len() {
        let chunk = &bytes[at..at + 4];
        let length = u32::from_le_bytes(bytes[at + 4..at + 8].try_into().unwrap()) as usize;
        at += 8;
        assert!(at + length <= bytes.len());
        if chunk == kind {
            return bytes[at..at + length].to_vec();
        }
        at += length + length % 2;
    }
    panic!(
        "no {} chunk in {}",
        String::from_utf8_lossy(kind),
        path.display()
    )
}

/// The fmt chunk of a WAV file: (channels, sample rate).
fn wav_fmt(path: &Path) -> (u16, u32) {
    let fmt = wav_chunk(path, b"fmt ");
    (
        u16::from_le_bytes(fmt[2..4].try_into().unwrap()),
        u32::from_le_bytes(fmt[4..8].try_into().unwrap()),
    )
}

/// The data chunk as 16-bit little-endian samples.
fn wav_i16(path: &Path) -> Vec<i16> {
    wav_chunk(path, b"data")
        .chunks_exact(2)
        .map(|s| i16::from_le_bytes(s.try_into().unwrap()))
        .collect()
}

/// The data chunk as 24-bit little-endian samples, sign-extended to i32.
fn wav_i24(path: &Path) -> Vec<i32> {
    wav_chunk(path, b"data")
        .chunks_exact(3)
        .map(|s| i32::from_le_bytes([s[0], s[1], s[2], if s[2] & 0x80 != 0 { 0xFF } else { 0x00 }]))
        .collect()
}

/// The data chunk as 32-bit IEEE floating-point samples.
fn wav_f32(path: &Path) -> Vec<f32> {
    wav_chunk(path, b"data")
        .chunks_exact(4)
        .map(|s| f32::from_le_bytes(s.try_into().unwrap()))
        .collect()
}

struct Server(Child);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// The --serve endpoint of a running server over one data directory.
struct Endpoint {
    addr: String,
    key: String,
    _server: Server,
}

fn serve(dir: &Path) -> Endpoint {
    // The headless server answers only when MCP is enabled in the connections.
    fs::write(
        dir.join("settings"),
        ["", "", "", "", "", "", "", "", "", "true", ""].join("\n"),
    )
    .unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let mut server = Server(
        process(dir)
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut endpoint_line = String::new();
    BufReader::new(server.0.stdout.take().unwrap())
        .read_line(&mut endpoint_line)
        .unwrap();
    let addr = format!("127.0.0.1:{port}");
    assert_eq!(endpoint_line.trim(), format!("http://{addr}/mcp"));
    let key = fs::read_to_string(dir.join("server.key")).unwrap();
    Endpoint {
        addr,
        key,
        _server: server,
    }
}

impl Endpoint {
    fn raw_body(&self, body: &str) -> Value {
        let mut stream = TcpStream::connect(&self.addr).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(
            stream,
            "POST /mcp HTTP/1.1\r\nHost: {}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",
            self.addr,
            self.key.trim(),
            body.len()
        )
        .unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap()
    }

    fn rpc(&self, method: &str, params: Value) -> Value {
        let body = json!({"jsonrpc":"2.0","id":1,"method":method,"params":params}).to_string();
        self.raw_body(&body)["result"].clone()
    }

    fn call(&self, name: &str, args: Value) -> Value {
        self.rpc("tools/call", json!({"name":name,"arguments":args}))
    }
}

#[test]
fn pvf_is_detected_alongside_the_existing_formats() {
    use disc_library::audio_codecs::pvf::{decode_pvf, parse_pvf_header};
    use disc_library::media_organizer::{
        default_extensions_csv, probe_magic, MediaSignature, DEFAULT_MEDIA_EXTENSIONS,
    };
    use disc_library::settings_registry::{SettingValue, SettingsRegistry};
    use disc_library::watch_folder_convert::{classify_file, ConvertKind};

    // Both version markers detect as the PVF signature ...
    let binary = pvf_binary(1, 8000, 16, &[-32768, 0, 32767]);
    let ascii = pvf_ascii(44100, 16, "-32768 0 32767\n");
    assert_eq!(probe_magic(&binary), Some(MediaSignature::Pvf));
    assert_eq!(probe_magic(&ascii), Some(MediaSignature::Pvf));
    assert_eq!(MediaSignature::Pvf.label(), "pvf");
    assert_eq!(MediaSignature::Pvf.canonical_extension(), "pvf");

    // ... alongside the existing formats: a WAV file still probes as Wave.
    let dir = scratch("detect");
    let wav = dir.join("tone.wav");
    write_wav_i16(&wav, 8000, 1, &[0, 4096, -4096]);
    let wav_bytes = fs::read(&wav).unwrap();
    assert_eq!(probe_magic(&wav_bytes), Some(MediaSignature::Wave));

    // The extension lists recognize pvf ...
    assert!(DEFAULT_MEDIA_EXTENSIONS.contains(&"pvf"));
    let csv = default_extensions_csv();
    assert!(csv.ends_with("au,snd,pvf"), "{csv}");
    // ... and the settings registry default is exactly the organizer list.
    let registry = SettingsRegistry::new();
    let descriptor = registry
        .descriptor("organizer.extensions")
        .expect("the organizer.extensions descriptor");
    assert_eq!(descriptor.default, SettingValue::Text(csv));

    // The watch-folder classifier queues PVF files as audio ...
    assert_eq!(
        classify_file(Path::new("clip.pvf")),
        Some(ConvertKind::Audio)
    );
    assert_eq!(
        classify_file(Path::new("clip.mp4")),
        Some(ConvertKind::Video)
    );

    // Sample fidelity: every width normalizes against its own full scale.
    let track = decode_pvf(&pvf_binary(1, 8000, 16, &[-32768, -256, 0, 256, 32767])).unwrap();
    assert_eq!(track.sample_rate, 8000);
    assert_eq!(track.channels, 1);
    assert_eq!(
        track.samples,
        vec![-1.0, -0.0078125, 0.0, 0.0078125, 32767.0 / 32768.0]
    );

    let track = decode_pvf(&pvf_binary(1, 8000, 8, &[-128, -1, 0, 127])).unwrap();
    assert_eq!(track.samples, vec![-1.0, -0.0078125, 0.0, 0.9921875]);

    // Stereo frames stay interleaved.
    let track = decode_pvf(&pvf_binary(2, 44100, 8, &[-128, 127, 0, 64])).unwrap();
    assert_eq!(track.channels, 2);
    assert_eq!(track.samples, vec![-1.0, 0.9921875, 0.0, 0.5]);

    // 32-bit samples normalize against 2^31.
    let track = decode_pvf(&pvf_binary(
        1,
        48000,
        32,
        &[i32::MIN as i64, -1, 1, i32::MAX as i64],
    ))
    .unwrap();
    assert_eq!(track.samples[0], -1.0);
    assert_eq!(track.samples[1], -(1.0 / 2147483648.0));
    assert_eq!(track.samples[2], 1.0 / 2147483648.0);
    assert_eq!(track.samples[3], (i32::MAX as f64 / 2147483648.0) as f32);

    // ASCII samples clamp to the declared width like the reference reader.
    let track = decode_pvf(&pvf_ascii(8000, 16, "-32768 0 32767 40000\n")).unwrap();
    assert_eq!(
        track.samples,
        vec![-1.0, 0.0, 32767.0 / 32768.0, 32767.0 / 32768.0]
    );

    // A comment trailing the header integers is preserved and the file
    // still decodes.
    let mut commented = b"PVF1\n1 8000 16  voicemail from the exchange\n".to_vec();
    commented.extend_from_slice(&(-32768i16).to_be_bytes());
    commented.extend_from_slice(&32767i16.to_be_bytes());
    let header = parse_pvf_header(&commented).unwrap();
    assert_eq!(
        header.comments.as_deref(),
        Some("voicemail from the exchange")
    );
    let track = decode_pvf(&commented).unwrap();
    assert_eq!(track.samples, vec![-1.0, 32767.0 / 32768.0]);
}

#[test]
fn pvf_converts_through_the_cli_to_wav() {
    let dir = scratch("convert");

    // 16-bit samples pass through at their native width, bit-exact.
    let source = dir.join("sixteen.pvf");
    fs::write(
        &source,
        pvf_binary(1, 8000, 16, &[-32768, -256, 0, 256, 32767]),
    )
    .unwrap();
    let output = dir.join("sixteen.wav");
    cli_ok(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ],
    );
    assert_eq!(wav_fmt(&output), (1, 8000));
    assert_eq!(wav_i16(&output), vec![-32768, -256, 0, 256, 32767]);

    // 8-bit samples expand to left-aligned 16-bit integers.
    let source = dir.join("eight.pvf");
    fs::write(&source, pvf_binary(2, 44100, 8, &[-128, 127, 64, -64])).unwrap();
    let output = dir.join("eight.wav");
    cli_ok(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ],
    );
    assert_eq!(wav_fmt(&output), (2, 44100));
    assert_eq!(wav_i16(&output), vec![-32768, 32512, 16384, -16384]);

    // 32-bit samples fold into the pipeline's 24-bit ceiling by rounding,
    // and --bit-depth 24 preserves that fold exactly in the output.
    let source = dir.join("thirtytwo.pvf");
    fs::write(
        &source,
        pvf_binary(1, 48000, 32, &[i32::MIN as i64, 255, 256, i32::MAX as i64]),
    )
    .unwrap();
    let output = dir.join("thirtytwo.wav");
    cli_ok(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
            "--bit-depth",
            "24",
        ],
    );
    assert_eq!(wav_fmt(&output), (1, 48000));
    assert_eq!(wav_i24(&output), vec![-8388608, 1, 1, 8388607]);

    // The default 16-bit output truncates the fold to its 16-bit range.
    let output = dir.join("thirtytwo-16.wav");
    cli_ok(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ],
    );
    assert_eq!(wav_i16(&output), vec![-32768, 0, 0, 32767]);

    // ASCII PVF2 files convert through the same path.
    let source = dir.join("ascii.pvf");
    fs::write(&source, pvf_ascii(8000, 16, "-32768 0 32767\n")).unwrap();
    let output = dir.join("ascii.wav");
    cli_ok(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ],
    );
    assert_eq!(wav_i16(&output), vec![-32768, 0, 32767]);

    // Detection is by content, not by extension: PVF bytes under a .txt
    // name still convert.
    let source = dir.join("disguise.txt");
    fs::write(&source, pvf_binary(1, 8000, 16, &[-32768, 32767])).unwrap();
    let output = dir.join("disguise.wav");
    cli_ok(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ],
    );
    assert_eq!(wav_i16(&output), vec![-32768, 32767]);

    // A batch folder converts every PVF file it holds.
    let batch = dir.join("batch");
    fs::create_dir_all(&batch).unwrap();
    fs::write(&batch.join("a.pvf"), pvf_binary(1, 8000, 16, &[0, 32767])).unwrap();
    fs::write(&batch.join("b.pvf"), pvf_binary(1, 8000, 16, &[-32768, 0])).unwrap();
    let batch_out = dir.join("batch-out");
    let report = cli_ok(
        &dir,
        &[
            "--convert",
            batch.to_str().unwrap(),
            batch_out.to_str().unwrap(),
            "--format",
            "wav",
        ],
    );
    let v: Value = serde_json::from_str(&report).unwrap();
    assert_eq!(v["converted"], json!(2), "{report}");
    assert_eq!(v["failed"], json!(0), "{report}");
    assert_eq!(v["errors"], json!([]), "{report}");
    assert_eq!(wav_i16(&batch_out.join("a.wav")), vec![0, 32767]);
    assert_eq!(wav_i16(&batch_out.join("b.wav")), vec![-32768, 0]);
}

#[test]
fn pvf_serves_over_rpc() {
    let dir = scratch("rpc");

    // One second of 440 Hz tone at 48 kHz, 16-bit, 0.25 amplitude.
    let rate = 48_000u32;
    let samples: Vec<i64> = (0..rate)
        .map(|i| {
            let phase = 2.0 * std::f64::consts::PI * 440.0 * f64::from(i) / f64::from(rate);
            (phase.sin() * 0.25 * 32767.0).round() as i64
        })
        .collect();
    let source = dir.join("tone.pvf");
    fs::write(&source, pvf_binary(1, rate, 16, &samples)).unwrap();

    let endpoint = serve(&dir);
    let output = dir.join("loud.wav");
    let result = endpoint.call(
        "audio_loudness",
        json!({"source": source, "output": output}),
    );
    assert_eq!(result["isError"], false, "{result}");
    assert!(output.is_file(), "the RPC wrote no output");
    // The output keeps the source geometry and carries the tone through the
    // loudness chain.
    assert_eq!(wav_fmt(&output), (1, 48_000));
    let rendered = wav_f32(&output);
    assert!(!rendered.is_empty(), "the RPC output holds no samples");
    assert!(
        rendered.iter().any(|s| s.abs() > 0.001),
        "the PVF tone vanished through the loudness chain"
    );

    // A malformed PVF surfaces as a scoped RPC error, not a crash.
    let bad = dir.join("bad.pvf");
    fs::write(&bad, b"PVF1\n0 8000 16\n").unwrap();
    let refused = endpoint.call(
        "audio_loudness",
        json!({"source": bad, "output": dir.join("bad.wav")}),
    );
    assert_eq!(refused["isError"], true, "{refused}");
    assert!(
        refused.to_string().contains("bad channel count 0"),
        "{refused}"
    );
}

#[test]
fn pvf_reports_malformed_and_truncated_files() {
    let dir = scratch("malformed");
    let cases: Vec<(Vec<u8>, &str)> = vec![
        (b"PVF1\n0 8000 16\n".to_vec(), "bad channel count 0"),
        (b"PVF1\n33 8000 16\n".to_vec(), "bad channel count 33"),
        (b"PVF1\n1 99999 16\n".to_vec(), "bad sample rate 99999"),
        (b"PVF1\n1 8000 12\n".to_vec(), "bad sample size 12"),
        (b"PVF1\n1 8000 16".to_vec(), "truncated header line"),
        (
            {
                let mut bytes = b"PVF1\n1 8000 16\n".to_vec();
                bytes.extend_from_slice(&[0x00, 0x01, 0x02]);
                bytes
            },
            "truncated sample data",
        ),
        (b"PVF2\n1 8000 16\n12 34 x\n".to_vec(), "malformed sample"),
    ];
    for (index, (bytes, expected)) in cases.iter().enumerate() {
        let source = dir.join(format!("bad{index}.pvf"));
        fs::write(&source, bytes).unwrap();
        let output = dir.join(format!("bad{index}.wav"));
        let err = cli_error(
            &dir,
            &[
                "--convert",
                source.to_str().unwrap(),
                output.to_str().unwrap(),
            ],
        );
        assert!(
            err.contains(expected),
            "bad{index}.pvf: {err} does not carry {expected:?}"
        );
        assert!(
            !output.exists(),
            "the failed conversion of bad{index}.pvf still wrote an output"
        );
    }

    // Content that is not PVF fails with the generic detection error: the
    // pipeline decides by bytes, never by the .pvf extension.
    let source = dir.join("xvf.pvf");
    fs::write(&source, b"XVF1\n1 8000 16\n\x00\x00").unwrap();
    let output = dir.join("xvf.wav");
    let err = cli_error(
        &dir,
        &[
            "--convert",
            source.to_str().unwrap(),
            output.to_str().unwrap(),
        ],
    );
    assert!(err.contains("Unsupported source format"), "{err}");
    assert!(!output.exists());
}
