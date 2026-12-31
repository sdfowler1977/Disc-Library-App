// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Playable input, independent sample checks and public CLI / served requests.
//! Only the shipped executable runs as a child process.
use disc_library::audio_codecs::{alac, flac, PcmTrack};
use disc_library::hdr_replay_widgets::{canonical_json, parse_json, Json};
use disc_library::media_pipeline::{
    compute::ComputeTopology,
    h264::{H264EncoderConfig, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer},
    types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

struct Fixture(PathBuf);
impl Fixture {
    fn new(label: &str) -> Self {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!("bitcrusher-{label}-{}", std::process::id()));
        fs::create_dir_all(&root).unwrap();
        Self(root)
    }
    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command
            .env("DISC_LIBRARY_DATA", &self.0)
            .current_dir(&self.0);
        command
    }
    fn cli(&self, args: &[&str], success: bool) -> String {
        let out = self.command().args(args).output().unwrap();
        let stdout = String::from_utf8(out.stdout).unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert_eq!(
            out.status.success(),
            success,
            "{args:?} returned {stdout} {stderr}"
        );
        if success {
            stdout
        } else {
            format!("{stdout}{stderr}")
        }
    }
    fn render(&self, body: &str) -> Json {
        parse_json(&self.cli(&["--audio-bitcrusher", body], true)).unwrap()
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn field<'a>(doc: &'a Json, key: &str) -> &'a Json {
    let Json::Object(map) = doc else {
        panic!("Missing object for {key} in {doc:?}")
    };
    map.get(key)
        .unwrap_or_else(|| panic!("Missing {key} in {doc:?}"))
}

fn tone(channels: usize, frames: usize) -> PcmTrack {
    let samples = (0..frames)
        .flat_map(|i| {
            (0..channels).map(move |ch| {
                let hz = 263.0 + 41.0 * ch as f32;
                (std::f32::consts::TAU * hz * i as f32 / 48000.0).sin() * 0.6
            })
        })
        .collect();
    PcmTrack::new(48000, channels, samples)
}

// Extensible PCM with an explicit layout and a cue in the middle.
fn wave(channels: u16, frames: usize) -> Vec<u8> {
    let mut bytes = b"RIFF\0\0\0\0WAVEfmt ".to_vec();
    bytes.extend(40u32.to_le_bytes());
    bytes.extend(0xfffeu16.to_le_bytes());
    bytes.extend(channels.to_le_bytes());
    bytes.extend(48000u32.to_le_bytes());
    bytes.extend((96000 * u32::from(channels)).to_le_bytes());
    bytes.extend((channels * 2).to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(22u16.to_le_bytes());
    bytes.extend(16u16.to_le_bytes());
    bytes.extend(if channels == 6 { 0x60fu32 } else { 4u32 }.to_le_bytes());
    bytes.extend([1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113]);
    bytes.extend(b"cue ");
    bytes.extend(28u32.to_le_bytes());
    bytes.extend(1u32.to_le_bytes());
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(b"data");
    bytes.extend([0; 8]);
    bytes.extend((frames as u32 / 2).to_le_bytes());
    bytes.extend(b"data");
    let track = tone(channels as usize, frames);
    bytes.extend((track.samples.len() as u32 * 2).to_le_bytes());
    for sample in track.samples {
        bytes.extend(((sample * 32768.0).round() as i16).to_le_bytes());
    }
    let size = bytes.len() as u32 - 8;
    bytes[4..8].copy_from_slice(&size.to_le_bytes());
    bytes
}
const HEADER: usize = 104;

#[test]
fn mono_cli_matches_quantization_hold_and_mix_and_protects_output() {
    let f = Fixture::new("mono");
    let original = wave(1, 48000);
    fs::write(f.path("tone.wav"), &original).unwrap();
    let report = f.render(r#"{"source":"tone.wav","output":"out.wav","workers":37,"buffer_frames":509,"bit_depth":5,"rate_divisor":7,"mix":0.75}"#);
    assert_eq!(field(&report, "workers_used"), &Json::Int(37));
    let out = fs::read(f.path("out.wav")).unwrap();
    assert_eq!(original[..HEADER], out[..HEADER]);
    assert_eq!(out.len(), original.len());
    let sample = |bytes: &[u8], i: usize| {
        i16::from_le_bytes(
            bytes[HEADER + 2 * i..HEADER + 2 * i + 2]
                .try_into()
                .unwrap(),
        )
    };
    for i in 0..48000 {
        let dry = f64::from(sample(&original, i));
        let held = f64::from(sample(&original, i / 7 * 7));
        let quantized = (held / 2048.0).round() * 2048.0;
        assert_eq!(
            sample(&out, i),
            (dry * 0.25 + quantized * 0.75).round() as i16,
            "frame {i}"
        );
    }
    for (source, option) in [
        ("missing.wav", r#""overwrite":true"#),
        ("tone.wav", r#""overwrite":false"#),
        ("tone.wav", r#""overwrite":true,"mix":2"#),
        ("tone.wav", r#""overwrite":true,"bit_depth":0"#),
        ("tone.wav", r#""overwrite":true,"track":1"#),
        ("tone.wav", r#""overwrite":true,"rate_divisor":0.5"#),
        ("tone.wav", r#""overwrite":true,"dither":"unknown""#),
        ("tone.wav", r#""overwrite":true,"action":"invalid""#),
        ("tone.wav", r#""overwrite":true,"action":"preview""#),
    ] {
        let req = format!(r#"{{"source":"{source}","output":"out.wav",{option}}}"#);
        f.cli(&["--audio-bitcrusher", &req], false);
        assert_eq!(fs::read(f.path("out.wav")).unwrap(), out);
    }
    f.cli(
        &[
            "--audio-bitcrusher",
            r#"{"source":"tone.wav","output":"tone.wav","overwrite":true}"#,
        ],
        false,
    );
    assert_eq!(fs::read(f.path("tone.wav")).unwrap(), original);
    fs::hard_link(f.path("tone.wav"), f.path("alias.wav")).unwrap();
    f.cli(
        &[
            "--audio-bitcrusher",
            r#"{"source":"tone.wav","output":"alias.wav","overwrite":true}"#,
        ],
        false,
    );
    assert_eq!(fs::read(f.path("alias.wav")).unwrap(), original);
    f.render(r#"{"source":"tone.wav","output":"out.wav","overwrite":true,"mix":0}"#);
    assert_eq!(fs::read(f.path("out.wav")).unwrap(), original);
}

#[test]
fn surround_dither_is_reproducible_across_resource_modes_and_settings_layers() {
    let f = Fixture::new("surround");
    let src = wave(6, 16007);
    fs::write(f.path("six.wav"), &src).unwrap();
    f.cli(&["--settings-set",r#"audio_bitcrusher={"bit_depth":7,"dither":"triangular","rate_divisor":3.5,"seed":87}"#],true);
    for invalid in [
        r#"audio_bitcrusher={"mix":-1}"#,
        r#"audio_bitcrusher={"overwrite":true}"#,
        r#"audio_bitcrusher={"source":"file"}"#,
    ] {
        f.cli(&["--settings-set", invalid], false);
    }
    let a = f.render(r#"{"source":"six.wav","output":"parallel.wav","buffer_frames":103,"resource_mode":"yolo"}"#);
    let available = std::thread::available_parallelism().unwrap().get() as i64;
    assert_eq!(field(&a, "workers"), &Json::Int(available));
    assert_eq!(field(&a, "workers_used"), &Json::Int(available.min(103)));
    assert_eq!(field(&a, "bit_depth"), &Json::Int(7));
    f.render(r#"{"source":"six.wav","output":"serial.wav","workers":1,"buffer_frames":41}"#);
    let out = fs::read(f.path("parallel.wav")).unwrap();
    assert_eq!(out, fs::read(f.path("serial.wav")).unwrap());
    assert_ne!(out, src);
    assert_eq!(out[..HEADER], src[..HEADER]);
    for (i, frame) in out[HEADER..].chunks_exact(12).enumerate() {
        let capture = (i * 2 / 7 * 7).div_ceil(2);
        assert_eq!(
            frame,
            &out[HEADER + capture * 12..HEADER + capture * 12 + 12]
        );
        for (ch, bytes) in frame.chunks_exact(2).enumerate() {
            let sample = i16::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(sample % 512, 0);
            let pos = HEADER + 12 * capture + 2 * ch;
            let dry = i16::from_le_bytes(src[pos..pos + 2].try_into().unwrap());
            assert!(sample.abs_diff(dry) <= 768);
        }
    }
    f.render(r#"{"source":"six.wav","output":"seed.wav","seed":91,"workers":2}"#);
    assert_ne!(out, fs::read(f.path("seed.wav")).unwrap());
}

#[test]
fn float64_wave_retains_the_low_bits_and_refuses_nonfinite_input_after_prior_buffers() {
    let f = Fixture::new("precision");
    let data = (0..4107)
        .map(|i| (i as f64 * 0.12).sin() * 0.45)
        .collect::<Vec<_>>();
    let mut src = b"RIFF".to_vec();
    let size = data.len() as u32 * 8;
    src.extend((36 + size).to_le_bytes());
    src.extend(b"WAVEfmt ");
    src.extend(16u32.to_le_bytes());
    src.extend([3, 0, 1, 0]);
    src.extend(48000u32.to_le_bytes());
    src.extend(384000u32.to_le_bytes());
    src.extend([8, 0, 64, 0]);
    src.extend(b"data");
    src.extend(size.to_le_bytes());
    src.extend(data.iter().flat_map(|x| x.to_le_bytes()));
    fs::write(f.path("float.wav"), &src).unwrap();
    let body = r#"{"source":"float.wav","output":"processed.wav","buffer_frames":59,"workers":2,"bit_depth":32,"rate_divisor":1,"mix":0.5,"overwrite":true}"#;
    f.render(body);
    let good = fs::read(f.path("processed.wav")).unwrap();
    for (raw, x) in good[44..].chunks_exact(8).zip(data) {
        let scaled = (x * 2147483648.0).round() / 2147483648.0;
        assert_eq!(
            f64::from_le_bytes(raw.try_into().unwrap()),
            0.5 * (x + scaled)
        );
    }
    let last = src.len() - 8;
    src[last..].copy_from_slice(&f64::NAN.to_le_bytes());
    fs::write(f.path("float.wav"), src).unwrap();
    assert!(f
        .cli(&["--audio-bitcrusher", body], false)
        .contains("finite"));
    assert_eq!(fs::read(f.path("processed.wav")).unwrap(), good);
    assert!(!fs::read_dir(&f.0).unwrap().any(|e| e
        .unwrap()
        .file_name()
        .to_string_lossy()
        .starts_with(".bitcrusher-")));
}

struct Server(Child, u16, String);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Server {
    fn start(f: &Fixture) -> Self {
        let mut flags = [""; 11];
        flags[9] = "true";
        fs::write(f.path("settings"), flags.join("\n")).unwrap();
        let port = TcpListener::bind(("127.0.0.1", 0))
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let mut server = Self(
            f.command()
                .args(["--serve", &port.to_string()])
                .stdout(Stdio::piped())
                .spawn()
                .unwrap(),
            port,
            String::new(),
        );
        let mut banner = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert!(banner.contains("/mcp"), "{banner}");
        server.2 = fs::read_to_string(f.path("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        server
    }
    fn post(&self, body: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", self.1)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Length: {}\r\n\r\n{body}",self.1,self.2,body.len()).unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        response
    }
    fn call(&self, name: &str, args: &str) -> Json {
        let response = self.post(&format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{name}","arguments":{args}}}}}"#
        ));
        let text = response.split_once("\r\n\r\n").unwrap().1;
        let reply = parse_json(text).unwrap_or_else(|e| panic!("{e}: {text}"));
        field(&reply, "result").clone()
    }
}

#[test]
fn served_cancellation_during_render_leaves_the_prior_file_and_server_available() {
    let f = Fixture::new("cancel");
    let prior = wave(1, 24000);
    fs::write(f.path("tone.wav"), wave(1, 480000)).unwrap();
    fs::write(f.path("mix.wav"), &prior).unwrap();
    let server = Server::start(&f);
    let body = r#"{"source":"tone.wav","output":"mix.wav","overwrite":true,"buffer_frames":4,"workers":2}"#;
    std::thread::scope(|scope| {
        let work = scope.spawn(|| server.call("audio_bitcrusher", body));
        let deadline = std::time::Instant::now() + Duration::from_secs(20);
        loop {
            let staged = fs::read_dir(&f.0).unwrap().flatten().any(|d| {
                d.file_name().to_string_lossy().starts_with(".bitcrusher-")
                    && d.path()
                        .join("mix.wav")
                        .metadata()
                        .is_ok_and(|m| m.len() > HEADER as u64)
            });
            if staged {
                break;
            }
            assert!(
                !work.is_finished() && std::time::Instant::now() < deadline,
                "No active render"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        let ack = server.post(
            r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}}"#,
        );
        assert!(ack.contains(" 202 "), "{ack}");
        let refusal = work.join().unwrap();
        assert_eq!(field(&refusal, "isError"), &Json::Bool(true));
        assert!(
            canonical_json(&refusal).to_lowercase().contains("cancel"),
            "{refusal:?}"
        );
    });
    assert_eq!(fs::read(f.path("mix.wav")).unwrap(), prior);
    assert!(!fs::read_dir(&f.0)
        .unwrap()
        .flatten()
        .any(|d| d.file_name().to_string_lossy().starts_with(".bitcrusher-")));
    let retry = server.call(
        "audio_bitcrusher",
        &body.replace("\"buffer_frames\":4", "\"buffer_frames\":8192"),
    );
    assert_eq!(field(&retry, "isError"), &Json::Bool(false), "{retry:?}");
    assert_ne!(fs::read(f.path("mix.wav")).unwrap(), prior);
}

#[test]
fn served_rpc_scopes_missing_input_then_renders_playable_lossless_audio() {
    let f = Fixture::new("rpc");
    let source = flac::encode_flac(&tone(2, 24000)).unwrap();
    fs::write(f.path("in.flac"), &source).unwrap();
    fs::write(f.path("out.flac"), &source).unwrap();
    let server = Server::start(&f);
    for body in [
        r#"{"source":"missing.flac","output":"out.flac","overwrite":true}"#,
        r#"{"source":"in.flac","output":"out.flac","overwrite":true,"bogus":17}"#,
    ] {
        let refusal = server.call("audio_bitcrusher", body);
        assert_eq!(field(&refusal, "isError"), &Json::Bool(true), "{refusal:?}");
        assert_eq!(fs::read(f.path("out.flac")).unwrap(), source);
        let jobs = server.call("list_jobs", "{}");
        assert_eq!(field(&jobs, "isError"), &Json::Bool(false));
    }
    let body = r#"{"source":"in.flac","output":"out.flac","overwrite":true,"bit_depth":4,"mix":1,"dither":"off","rate_divisor":5,"buffer_frames":331,"workers":4}"#;
    let reply = server.call("audio_bitcrusher", body);
    assert_eq!(
        field(&reply, "isError"),
        &Json::Bool(false),
        "{}",
        canonical_json(&reply)
    );
    let report = field(&reply, "structuredContent");
    assert_eq!(field(report, "workers_used"), &Json::Int(4));
    let output = fs::read(f.path("out.flac")).unwrap();
    let decoded = flac::decode_flac(&output).unwrap();
    assert_eq!(
        (decoded.channels, decoded.sample_rate, decoded.frames()),
        (2, 48000, 24000)
    );
    assert!(decoded.samples.iter().any(|x| x.abs() > 0.3));
    for hold in decoded.samples.chunks(10) {
        for frame in hold.chunks_exact(2) {
            assert_eq!(frame, &hold[..2]);
        }
    }
    let preview = server.call(
        "audio_bitcrusher",
        r#"{"input":{"action":"preview","source":"out.flac","hardware":false,"mix":0}}"#,
    );
    assert_eq!(
        field(&preview, "isError"),
        &Json::Bool(false),
        "{preview:?}"
    );
    assert_eq!(
        field(
            field(field(&preview, "structuredContent"), "monitor"),
            "frames"
        ),
        &Json::Int(24000)
    );
    f.render(&body.replace("out.flac", "local.flac"));
    assert_eq!(fs::read(f.path("local.flac")).unwrap(), output);
}

#[test]
fn high_bit_depths_render_near_lossless_over_cli_and_served_rpc() {
    let f = Fixture::new("deep");
    let source = wave(1, 24000);
    fs::write(f.path("tone.wav"), &source).unwrap();
    // Fractional and arbitrarily high bit depths (including > 255) work cleanly
    // over both CLI and served RPC with no uncited 255-bit ceiling.
    let body = r#"{"source":"tone.wav","output":"deep.wav","bit_depth":256,"rate_divisor":1,"dither":"off","mix":1}"#;
    let report = f.render(&body.replace("deep.wav", "cli256.wav"));
    assert_eq!(field(&report, "bit_depth"), &Json::Int(256));
    let out = fs::read(f.path("cli256.wav")).unwrap();
    assert_eq!(out[..HEADER], source[..HEADER]);
    assert_eq!(out.len(), source.len());
    assert_eq!(out[HEADER..], source[HEADER..]);

    let report = f.render(
        r#"{"source":"tone.wav","output":"cli2048.wav","bit_depth":2048,"rate_divisor":1,"dither":"off","mix":1}"#,
    );
    assert_eq!(field(&report, "bit_depth"), &Json::Int(2048));
    assert_eq!(fs::read(f.path("cli2048.wav")).unwrap(), source);

    // Fractional bit depth (e.g. 1.5 bits) renders valid crushed output.
    let frac = f.render(
        r#"{"source":"tone.wav","output":"cli15.wav","bit_depth":1.5,"rate_divisor":1,"dither":"off","mix":1}"#,
    );
    assert_eq!(field(&frac, "bit_depth"), &Json::Float(1.5));
    assert_ne!(fs::read(f.path("cli15.wav")).unwrap(), source);

    // Below the 1-bit binary quantization minimum is refused before staging.
    f.cli(
        &[
            "--audio-bitcrusher",
            r#"{"source":"tone.wav","output":"deep05.wav","bit_depth":0.5}"#,
        ],
        false,
    );
    assert!(!f.path("deep05.wav").exists());

    let server = Server::start(&f);
    let reply = server.call("audio_bitcrusher", &body.replace("deep.wav", "rpc256.wav"));
    assert_eq!(
        field(&reply, "isError"),
        &Json::Bool(false),
        "{}",
        canonical_json(&reply)
    );
    let report = field(&reply, "structuredContent");
    assert_eq!(field(report, "bit_depth"), &Json::Int(256));
    assert_eq!(fs::read(f.path("rpc256.wav")).unwrap(), source);
}

#[test]
fn full_dsp_surface_renders_deterministically_over_cli_and_served_rpc() {
    let f = Fixture::new("full-surface");
    let source = wave(2, 24000);
    fs::write(f.path("stereo.wav"), &source).unwrap();
    let req = r#"{"source":"stereo.wav","output":"shaped.wav","bit_depth":5.5,"downsample_hz":8000,"low_bit_mode":"preserve","bit_op":"invert","bit_mask":2,"bit_copy_source":0,"in_gain_db":3.5,"out_gain_db":-2.0,"smooth":0.7,"scale":0.5,"jitter":0.4,"hp_cutoff_hz":120,"lp_cutoff_hz":6000,"dither":"triangular","seed":42,"mix":0.8,"workers":4,"buffer_frames":257}"#;
    let report = f.render(req);
    assert_eq!(
        field(&report, "low_bit_mode"),
        &Json::Str("preserve".into())
    );
    assert_eq!(field(&report, "bit_op"), &Json::Str("invert".into()));
    assert_eq!(field(&report, "smooth"), &Json::Float(0.7));
    assert_eq!(field(&report, "scale"), &Json::Float(0.5));
    assert_eq!(field(&report, "jitter"), &Json::Float(0.4));
    let tracks = match field(&report, "tracks") {
        Json::Array(arr) => arr,
        other => panic!("Expected tracks array, got {other:?}"),
    };
    assert_eq!(field(&tracks[0], "effective_rate_hz"), &Json::Float(8000.0));
    let cli_bytes = fs::read(f.path("shaped.wav")).unwrap();
    assert_ne!(cli_bytes, source);

    // Identical samples with single worker and different buffer size.
    f.render(
        &req.replace("shaped.wav", "serial.wav")
            .replace("\"workers\":4", "\"workers\":1")
            .replace("\"buffer_frames\":257", "\"buffer_frames\":97"),
    );
    assert_eq!(fs::read(f.path("serial.wav")).unwrap(), cli_bytes);

    // Nyquist violation on filter cutoff is refused cleanly without touching output.
    f.cli(
        &[
            "--audio-bitcrusher",
            r#"{"source":"stereo.wav","output":"bad-lp.wav","lp_cutoff_hz":24000}"#,
        ],
        false,
    );
    assert!(!f.path("bad-lp.wav").exists());

    // Served RPC matches CLI bit-for-bit.
    let server = Server::start(&f);
    let reply = server.call("audio_bitcrusher", &req.replace("shaped.wav", "rpc.wav"));
    assert_eq!(
        field(&reply, "isError"),
        &Json::Bool(false),
        "{}",
        canonical_json(&reply)
    );
    assert_eq!(fs::read(f.path("rpc.wav")).unwrap(), cli_bytes);
}

fn movie(path: &Path) {
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut config = H264EncoderConfig::new(64, 48, 25, 800);
    config.b_frames = 0;
    let mut encoder = RealH264Encoder::with_config(config);
    let tags = MediaTags {
        title: "Track comparison".into(),
        ..Default::default()
    };
    let chapter = MarkerSpan {
        start_ms: 0,
        end_ms: 240,
        kind: MarkerKind::Chapter,
        label: "Opening scene".into(),
    };
    let mut writer = Mp4Writer::create(path, 64, 48, 25, &tags, &[chapter]).unwrap();
    writer.set_video_config(encoder.avcc_record());
    for i in 0..6u8 {
        let (coded, _) = encoder.encode_yuv420p(
            &topology,
            &[80 + 10 * i; 64 * 48],
            &[120; 768],
            &[140; 768],
            u64::from(i) * 40000,
            i == 0,
        );
        writer
            .write_video_sample(&coded.avcc_sample, coded.keyframe)
            .unwrap();
    }
    writer
        .set_video_durations(&[2700, 4500, 3600, 2700, 4500, 3600])
        .unwrap();
    for (name, lang, channels) in [("Commentary", *b"fra", 1), ("Main", *b"eng", 2)] {
        let (cookie, packets) = alac::encode_alac_packets(&tone(channels, 11520)).unwrap();
        let t = writer.add_audio(AudioTrackSpec::alac(
            name,
            lang,
            48000,
            channels as u16,
            cookie,
        ));
        writer.set_audio_default(t, channels == 2);
        writer.set_audio_lead_ms(t, channels as u64 * 12);
        for (data, n) in packets {
            writer
                .write_audio_sample_with_duration(t, &data, n)
                .unwrap();
        }
    }
    writer.finish().unwrap();
}

fn packets(path: &Path, track: &Mp4Track) -> Vec<Vec<u8>> {
    let mut file = File::open(path).unwrap();
    (0..track.sizes.len())
        .map(|i| mp4::read_sample(&mut file, track, i).unwrap())
        .collect()
}

#[test]
fn movie_preserves_video_packets_timing_chapters_and_unselected_audio() {
    let f = Fixture::new("movie");
    let input = f.path("movie.mp4");
    movie(&input);
    let tracks = mp4::read_tracks(&input).unwrap();
    assert_eq!(tracks.len(), 3);
    assert!(tracks[2].edit_delay_ticks > 0);
    let source =
        alac::decode_alac_packets(&tracks[2].alac_cookie, &packets(&input, &tracks[2])).unwrap();
    for output in ["mix.mp4", "mix.mov"] {
        let report=f.render(&format!(r#"{{"source":"movie.mp4","output":"{output}","bit_depth":6,"rate_divisor":9,"track":1,"buffer_frames":67,"workers":3}}"#));
        assert_eq!(field(&report, "video_preserved"), &Json::Bool(true));
        let path = f.path(output);
        let after = mp4::read_tracks(&path).unwrap();
        assert_eq!(after.len(), 3);
        for (index, (old, new)) in tracks.iter().zip(&after).enumerate() {
            assert_eq!(old.duration_ticks, new.duration_ticks);
            assert_eq!(old.timescale, new.timescale);
            assert_eq!(old.edit_delay_ticks, new.edit_delay_ticks);
            assert_eq!(old.media_start, new.media_start);
            assert_eq!((old.width, old.height), (new.width, new.height));
            assert_eq!(
                (old.language, old.enabled, &old.name),
                (new.language, new.enabled, &new.name)
            );
            if index != 2 {
                assert_eq!(old.sample_durations, new.sample_durations);
                assert_eq!(old.avcc_record, new.avcc_record);
                assert_eq!(packets(&input, old), packets(&path, new));
            }
        }
        let audio = &after[2];
        let processed = if audio.pcm.is_some() {
            audio
                .read_pcm_samples_f64(&mut File::open(&path).unwrap())
                .unwrap()
                .into_iter()
                .map(|s| s as f32)
                .collect()
        } else {
            alac::decode_alac_packets(&audio.alac_cookie, &packets(&path, audio))
                .unwrap()
                .samples
        };
        assert_eq!(processed.len(), source.samples.len());
        for (i, sample) in processed.iter().enumerate() {
            let dry = source.samples[i / 18 * 18 + i % 2];
            assert_eq!(*sample, (dry * 32.0).round() / 32.0);
        }
        let file = fs::read(&path).unwrap();
        for marker in ["Opening scene", "Track comparison"] {
            assert!(
                file.windows(marker.len()).any(|w| w == marker.as_bytes()),
                "{marker}"
            );
        }
    }
    f.cli(
        &[
            "--audio-bitcrusher",
            r#"{"source":"movie.mp4","output":"no-video.wav"}"#,
        ],
        false,
    );
    assert!(!f.path("no-video.wav").exists());
}

#[test]
fn matroska_preserves_delayed_blocks_and_alternate_audio_on_their_original_clocks() {
    use disc_library::media_pipeline::mkv::{self, MkvAudioTrack, MkvPacket, MkvVideoTrack};
    let f = Fixture::new("delayed");
    let base = f.path("video.mp4");
    movie(&base);
    let video = &mp4::read_tracks(&base).unwrap()[0];
    let picture = MkvVideoTrack {
        width: video.width,
        height: video.height,
        codec_id: "V_MPEG4/ISO/AVC".into(),
        codec_private: video.avcc_record.clone(),
        fps: (25, 1),
        packets: packets(&base, video)
            .into_iter()
            .enumerate()
            .map(|(i, data)| MkvPacket {
                timestamp_ms: i as u64 * 40,
                duration_ms: 40,
                keyframe: i == 0,
                data,
            })
            .collect(),
    };
    let mut audio = Vec::new();
    for (channels, delay) in [(2, 27), (1, 5)] {
        let (private, blocks) = flac::encode_flac_packets(&tone(channels, 11520)).unwrap();
        let mut pos = 0u64;
        let packets = blocks
            .into_iter()
            .map(|(data, n)| {
                let timestamp_ms = delay + pos / 48;
                pos += u64::from(n);
                MkvPacket {
                    timestamp_ms,
                    duration_ms: u64::from(n) / 48,
                    keyframe: true,
                    data,
                }
            })
            .collect();
        audio.push(MkvAudioTrack {
            codec_id: "A_FLAC".into(),
            codec_private: private,
            sample_rate: 48000,
            channels,
            bit_depth: 24,
            language: if channels == 2 { *b"eng" } else { *b"spa" },
            name: format!("Sound {channels}"),
            default_track: channels == 2,
            codec_delay_ns: 0,
            packets,
        });
    }
    let source = f.path("delay.mkv");
    mkv::write_mkv(&source, Some(&picture), &audio).unwrap();
    let before = mkv::read_mkv_media(&source).unwrap();
    let reply=f.render(r#"{"source":"delay.mkv","output":"mix.mkv","bit_depth":5,"rate_divisor":3,"track":0,"buffer_frames":127}"#);
    assert_eq!(field(&reply, "video_preserved"), &Json::Bool(true));
    if std::thread::available_parallelism().unwrap().get() > 1 {
        assert!(matches!(field(&reply,"workers_used"), Json::Int(n) if *n>1));
    }
    let after = mkv::read_mkv_media(&f.path("mix.mkv")).unwrap();
    assert_eq!(before.duration_ms, after.duration_ms);
    assert_eq!(after.tracks.len(), 3);
    assert_eq!(after.blocks.len(), before.blocks.len());
    let selected = after.tracks[1].track_number;
    assert_eq!(after.tracks[1].codec_id, "A_PCM/FLOAT/IEEE");
    assert_eq!(after.tracks[1].bit_depth, 32);
    let mut samples = Vec::new();
    for (old, new) in before.blocks.iter().zip(&after.blocks) {
        assert_eq!(
            (old.track_number, old.pts_ms),
            (new.track_number, new.pts_ms)
        );
        if old.track_number == selected {
            if samples.is_empty() {
                assert_eq!(new.pts_ms, 27);
            }
            samples.extend(
                new.data
                    .chunks_exact(4)
                    .map(|v| f32::from_le_bytes(v.try_into().unwrap())),
            );
        } else {
            assert_eq!(old.data, new.data);
            assert_eq!(old.duration_ms, new.duration_ms);
        }
    }
    let original = flac::decode_flac_packets(
        &audio[0].codec_private,
        &audio[0]
            .packets
            .iter()
            .map(|p| p.data.clone())
            .collect::<Vec<_>>(),
    )
    .unwrap();
    assert_eq!(samples.len(), original.samples.len());
    for (i, s) in samples.into_iter().enumerate() {
        assert_eq!(
            s,
            (original.samples[i / 6 * 6 + i % 2] * 16.0).round() / 16.0
        );
    }
    f.cli(
        &[
            "--audio-bitcrusher",
            "preview",
            r#"{"source":"mix.mkv","hardware":false,"track":0}"#,
        ],
        true,
    );
}

#[test]
fn high_rate_movie_keeps_precise_pcm_and_complete_compressed_access_units() {
    use disc_library::media_pipeline::{
        ac3,
        mp4::{Mp4Brand, PcmDepth},
    };
    let f = Fixture::new("high-rate");
    let base = f.path("base.mp4");
    movie(&base);
    let video = &mp4::read_tracks(&base).unwrap()[0];
    let input = f.path("source.mov");
    let mut writer = Mp4Writer::create(&input, 64, 48, 25, &MediaTags::default(), &[]).unwrap();
    writer.set_brand(Mp4Brand::QuickTime);
    writer.set_video_config(video.avcc_record.clone());
    for (i, packet) in packets(&base, video).iter().enumerate() {
        writer.write_video_sample(packet, i == 0).unwrap();
    }
    let pcm = writer.add_audio(AudioTrackSpec::pcm(
        "Studio",
        *b"eng",
        96000,
        1,
        PcmDepth::Float64,
    ));
    let alternate = writer.add_audio(AudioTrackSpec::ac3("Alternate", *b"fra", 48000, 2));
    let samples: Vec<f64> = (0..23040)
        .map(|i| (i as f64 * 0.015).sin() * 0.26)
        .collect();
    for block in samples.chunks(509) {
        let bytes: Vec<_> = block.iter().flat_map(|x| x.to_be_bytes()).collect();
        writer
            .write_audio_sample_with_duration(pcm, &bytes, block.len() as u32)
            .unwrap();
    }
    let mut encoder = ac3::Ac3StreamEncoder::new(48000, 2, 192).unwrap();
    let mut coded = encoder.push_f32(&tone(2, 7 * 1536 - 256).samples).unwrap();
    // The overlap tail is a separate access unit with its own timestamp.
    coded.extend(encoder.flush().unwrap());
    assert_eq!(coded.len(), 7);
    for (packet, frames) in coded {
        assert_eq!(frames, 1536);
        writer.write_audio_sample(alternate, &packet).unwrap();
    }
    writer.finish().unwrap();
    f.render(r#"{"source":"source.mov","output":"effect.mov","bit_depth":32,"mix":0.5,"rate_divisor":1,"workers":2,"buffer_frames":311}"#);
    let out = f.path("effect.mov");
    let tracks = mp4::read_tracks(&out).unwrap();
    assert_eq!(
        (tracks[1].sample_rate, tracks[1].duration_ticks),
        (96000, 23040)
    );
    assert_eq!(
        (tracks[2].sample_rate, tracks[2].duration_ticks),
        (48000, 7 * 1536)
    );
    let mut file = File::open(&out).unwrap();
    let result = tracks[1].read_pcm_samples_f64(&mut file).unwrap();
    assert_eq!(result.len(), samples.len());
    for (x, y) in samples.into_iter().zip(result) {
        assert_eq!(y, 0.5 * (x + (x * 2147483648.0).round() / 2147483648.0));
    }
    let alternate = tracks[2].read_pcm_samples_f64(&mut file).unwrap();
    assert_eq!(alternate.len(), 7 * 1536 * 2);
    assert!(alternate.iter().any(|v| v.abs() > 0.01));
}

#[test]
fn rf64_keeps_the_clock_across_pcm_chunks_and_rejects_truncated_audio() {
    let f = Fixture::new("rf64");
    let mut bytes = b"RF64\xff\xff\xff\xffWAVEds64".to_vec();
    bytes.extend(28u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(1515u64.to_le_bytes());
    bytes.extend(1000u64.to_le_bytes());
    bytes.extend(0u32.to_le_bytes());
    bytes.extend(b"fmt ");
    bytes.extend(16u32.to_le_bytes());
    bytes.extend([1, 0, 1, 0]);
    bytes.extend(48000u32.to_le_bytes());
    bytes.extend(144000u32.to_le_bytes());
    bytes.extend([3, 0, 24, 0]);
    let pcm: Vec<_> = tone(1, 1000)
        .samples
        .into_iter()
        .map(|x| (x * 8388608.0).round() as i32)
        .collect();
    let mut positions = Vec::new();
    for (start, end) in [(0, 505), (505, 1000)] {
        bytes.extend(b"data");
        let size = if start == 0 {
            u32::MAX
        } else {
            ((end - start) * 3) as u32
        };
        bytes.extend(size.to_le_bytes());
        for x in &pcm[start..end] {
            positions.push(bytes.len());
            bytes.extend(&x.to_le_bytes()[..3]);
        }
        bytes.push(0);
        bytes.extend(b"JUNK\x04\0\0\0tail");
    }
    let size = bytes.len() as u64 - 8;
    bytes[20..28].copy_from_slice(&size.to_le_bytes());
    fs::write(f.path("chunks.wav"), &bytes).unwrap();
    let request = r#"{"source":"chunks.wav","output":"out.wav","overwrite":true,"bit_depth":1,"buffer_frames":31,"rate_divisor":13,"workers":3}"#;
    f.render(request);
    let mut expected = bytes.clone();
    for (i, at) in positions.into_iter().enumerate() {
        let level = if pcm[i / 13 * 13] < 0 {
            -4194304i32
        } else {
            4194304
        };
        expected[at..at + 3].copy_from_slice(&level.to_le_bytes()[..3]);
    }
    assert_eq!(fs::read(f.path("out.wav")).unwrap(), expected);
    fs::write(f.path("chunks.wav"), &bytes[..bytes.len() - 32]).unwrap();
    f.cli(&["--audio-bitcrusher", request], false);
    assert_eq!(fs::read(f.path("out.wav")).unwrap(), expected);
}
