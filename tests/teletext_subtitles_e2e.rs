//! Exercise the shipped command, served tools and library on playable recordings.
#[path = "support/teletext.rs"]
mod recording;
use disc_library::{
    audio_codecs::mpeg_audio::decode_mpeg_audio,
    disc_mastering::bdmv_author::mpeg2_crc32,
    media_pipeline::{
        mpeg2::decode_mpeg2,
        transport::{demux, table_packet},
    },
    teletext_subtitles::{process, Action, Config},
};
use recording::{recording, styled_recording, AUDIO, PMT, TEXT, VIDEO};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::atomic::AtomicBool,
    time::Duration,
};

struct Session(PathBuf);
impl Session {
    fn new(name: &str) -> Self {
        let path = std::env::current_dir()
            .unwrap()
            .join("bloat/tmp")
            .join(format!("teletext-{name}-{}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        fs::write(path.join("source.ts"), recording(90000)).unwrap();
        Self(path)
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0)
            .env("HOME", &self.0)
            .current_dir(&self.0);
        cmd
    }
    fn cli(&self, args: &[&str], ok: bool) -> String {
        let result = self.command().args(args).output().unwrap();
        let stdout = String::from_utf8(result.stdout).unwrap();
        let stderr = String::from_utf8(result.stderr).unwrap();
        assert_eq!(result.status.success(), ok, "{args:?} {stdout} {stderr}");
        if ok {
            stdout
        } else {
            stderr
        }
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pid(packet: &[u8]) -> u16 {
    u16::from_be_bytes([packet[1] & 31, packet[2]])
}
fn payload(packet: &[u8]) -> &[u8] {
    let offset = if packet[3] & 32 != 0 {
        5 + packet[4] as usize
    } else {
        4
    };
    &packet[offset..]
}

fn set_text_pts(stream: &mut [u8], event: usize, pts: u64) {
    let packet = stream
        .chunks_exact_mut(188)
        .filter(|p| pid(p) == TEXT && p[1] & 64 != 0)
        .nth(event)
        .unwrap();
    let encoded = (0x21u64 << 32)
        | ((pts >> 30 & 7) << 33)
        | ((pts >> 15 & 32767) << 17)
        | (pts & 32767) << 1
        | 0x10001;
    packet[13..18].copy_from_slice(&encoded.to_be_bytes()[3..]);
}

fn verify_media(recording: &[u8]) {
    let tracks = demux(recording).unwrap();
    let video = tracks.iter().find(|t| t.pid == VIDEO).unwrap();
    let audio = tracks.iter().find(|t| t.pid == AUDIO).unwrap();
    let frames = decode_mpeg2(&video.bytes).unwrap();
    assert_eq!(frames.len(), 96);
    assert_eq!((frames[0].width, frames[0].height), (160, 96));
    let speech = decode_mpeg_audio(&audio.bytes).unwrap();
    assert_eq!((speech.channels, speech.sample_rate), (1, 16000));
    assert!(speech.samples.len() > 48000 && speech.samples.iter().any(|s| s.abs() > 0.01));
    assert_eq!(audio.language, *b"eng");
    assert_eq!(audio.first_pts, Some(90000));
    assert_eq!(video.first_pts, Some(90000));
    assert_eq!(video.packets.last().unwrap().pts, Some(90000 + 95 * 3003));
}

fn verify_embedding(source: &[u8], output: &[u8], target: u16) {
    let originals = source.chunks_exact(188).filter(|p| pid(p) != PMT);
    let kept = output
        .chunks_exact(188)
        .filter(|p| ![PMT, target].contains(&pid(p)));
    assert!(
        originals.eq(kept),
        "original media or metadata packets changed"
    );
    let mut tables = BTreeMap::new();
    let mut pmt_count = 0;
    let mut segments = Vec::<Vec<u8>>::new();
    let mut previous = None;
    for p in output.chunks_exact(188) {
        let start = p[1] & 64 != 0;
        if pid(p) == PMT {
            for table in table_packet(PMT, start, payload(p), &mut tables).unwrap() {
                assert_eq!(mpeg2_crc32(&table), 0);
                let expected = [
                    6,
                    0xe0 | (target >> 8) as u8,
                    target as u8,
                    0xf0,
                    10,
                    0x7f,
                    8,
                    0x20,
                    b'e',
                    b'n',
                    b'g',
                    8,
                    1,
                    1,
                    0,
                ];
                assert!(table.windows(expected.len()).any(|e| e == expected));
                pmt_count += 1;
            }
        } else if pid(p) == target {
            if let Some(cc) = previous {
                assert_eq!(p[3] & 15, (cc + 1) & 15);
            }
            previous = Some(p[3] & 15);
            if start {
                segments.push(vec![]);
            }
            segments.last_mut().unwrap().extend_from_slice(payload(p));
        }
    }
    assert_eq!(pmt_count, 8);
    assert_eq!(segments.len(), 3);
    for (i, pes) in segments.iter().enumerate() {
        assert_eq!(&pes[..4], &[0, 0, 1, 0xbd]);
        assert_eq!(u16::from_be_bytes([pes[4], pes[5]]) as usize, pes.len() - 6);
        assert_eq!(&pes[6..9], &[0x84, 0x80, 5]);
        let ts = pes[9..14]
            .iter()
            .fold(0u64, |acc, &b| (acc << 8) | b as u64);
        let pts = ((ts >> 33 & 7) << 30) | ((ts >> 17 & 32767) << 15) | (ts >> 1 & 32767);
        assert_eq!(pts, [90000, 112500, 202500][i]);
        assert_eq!(mpeg2_crc32(&pes[14..]), 0);
        assert_eq!(&pes[20..22], &[1, 1]);
        let len = u16::from_be_bytes([pes[22], pes[23]]) as usize;
        assert_eq!(len + 28, pes.len());
        let text = std::str::from_utf8(&pes[24..24 + len]).unwrap();
        if i == 1 {
            assert!(
                text.contains("First &amp; &lt;text&gt;<br/>Today"),
                "{text}"
            );
            assert!(text.contains("end=\"00:00:01.000000\""));
        }
        if i == 2 {
            assert!(text.contains("Second"));
        }
    }
}

#[test]
fn cli_saved_settings_page_language_format_and_scoped_failures() {
    let home = Session::new("cli");
    for invalid in [
        r#"{"page":999}"#,
        r#"{"output":"file.srt"}"#,
        r#"{"workers":-1}"#,
        r#"{"format":"wrong"}"#,
        r#"{"language":"bad!"}"#,
        r#"{"charset":"unknown"}"#,
    ] {
        home.cli(
            &["--settings-set", &format!("teletext_subtitles={invalid}")],
            false,
        );
    }
    home.cli(
        &[
            "--settings-set",
            r#"teletext_subtitles={"format":"vtt","workers":2,"language":"deu"}"#,
        ],
        true,
    );
    let info = home.cli(
        &[
            "--teletext-subtitles",
            "inspect",
            r#"{"source":"source.ts"}"#,
        ],
        true,
    );
    for key in [
        r#""page":777"#,
        r#""page":888"#,
        r#""workers":2"#,
        r#""active_workers":2"#,
    ] {
        assert!(info.contains(key), "{info}");
    }
    home.cli(
        &[
            "--teletext-subtitles",
            "extract",
            r#"{"source":"source.ts","output":"speech.vtt"}"#,
        ],
        true,
    );
    assert_eq!(
        fs::read_to_string(home.0.join("speech.vtt")).unwrap(),
        "WEBVTT\n\n00:00:00.250 --> 00:00:01.750\nGrüße\n\n"
    );
    let report=home.cli(&["--teletext-subtitles",r#"{"source":"source.ts","output":"speech.srt","pid":258,"language":"eng","page":888,"workers":45,"resource_mode":"yolo","format":"srt"}"#],true);
    assert!(report.contains(r#""workers":45"#), "{report}");
    assert!(report.contains(r#""active_workers":45"#), "{report}");
    let saved = fs::read_to_string(home.0.join("speech.srt")).unwrap();
    assert_eq!(saved,"1\n00:00:00,250 --> 00:00:01,250\nFirst &amp; &lt;text&gt;\nToday\n\n2\n00:00:01,250 --> 00:00:02,250\nSecond\n\n");
    for request in [
        r#"{"source":"missing.ts","output":"speech.srt"}"#,
        r#"{"source":"source.ts","page":888,"language":"ita","output":"speech.srt"}"#,
        r#"{"source":"source.ts","pid":400,"output":"speech.srt"}"#,
        r#"{"source":"source.ts","output":"speech.srt","action":"embed","output_pid":256}"#,
        r#"{"source":"source.ts","output":"speech.srt","page_typo":777}"#,
    ] {
        home.cli(&["--teletext-subtitles", request], false);
        assert_eq!(
            fs::read_to_string(home.0.join("speech.srt")).unwrap(),
            saved
        );
    }
    home.cli(
        &[
            "--teletext-subtitles",
            "extract",
            r#"{"source":"source.ts","output":"speech.ttml","format":"ttml","timeline":"pts"}"#,
        ],
        true,
    );
    let xml = fs::read_to_string(home.0.join("speech.ttml")).unwrap();
    assert!(
        xml.contains(r#"xml:lang="deu""#)
            && xml.contains(r#"begin="00:00:01.250000""#)
            && xml.contains("Grüße")
    );
}

#[test]
fn embedded_track_has_real_timed_segments_and_keeps_all_source_payloads() {
    let home = Session::new("embed");
    let original = fs::read(home.0.join("source.ts")).unwrap();
    verify_media(&original);
    home.cli(
        &[
            "--teletext-subtitles",
            "embed",
            r#"{"source":"source.ts","output":"embedded.ts","output_pid":420}"#,
        ],
        true,
    );
    let embedded = fs::read(home.0.join("embedded.ts")).unwrap();
    verify_embedding(&original, &embedded, 420);
    verify_media(&embedded);
    home.cli(
        &[
            "--teletext-subtitles",
            r#"{"source":"embedded.ts","output":"from-embedded.srt","language":"ger"}"#,
        ],
        true,
    );
    assert!(fs::read_to_string(home.0.join("from-embedded.srt"))
        .unwrap()
        .contains("Grüße"));
}

#[test]
fn wraparound_m2ts_parity_packets_and_worker_determinism() {
    let home = Session::new("clocks");
    let source = home.0.join("wrap.mts");
    let cancel = AtomicBool::new(false);
    let original = recording((1 << 33) - 45000);
    for (prefix, suffix) in [(0, 0), (4, 0), (0, 16), (0, 20)] {
        let mut stream = Vec::new();
        for p in original.chunks_exact(188) {
            stream.extend_from_slice(&[0; 4][..prefix]);
            stream.extend_from_slice(p);
            stream.extend_from_slice(&[0; 20][..suffix]);
        }
        fs::write(&source, stream).unwrap();
        for workers in [0, 1, 4] {
            let cfg = Config {
                workers,
                resource_mode: "yolo".into(),
                ..Config::default()
            };
            let report = process(&source, None, Action::Inspect, &cfg, &cancel).unwrap();
            assert_eq!(report.packet_bytes, 188 + prefix + suffix);
            assert_eq!(
                report.workers,
                if workers == 0 {
                    disc_library::memory_budget::host_cpu_cores()
                } else {
                    workers
                }
            );
            assert_eq!(report.cues.len(), 2);
            assert_eq!(report.cues[0].start, 22500);
            assert_eq!(report.cues[1].end, 202500);
            assert_eq!(report.cues[1].text, "Second");
        }
    }
}

#[test]
fn a_backward_page_clock_only_excludes_that_service() {
    let home = Session::new("backwards");
    let source = home.0.join("source.ts");
    let mut stream = fs::read(&source).unwrap();
    // The German page is cleared at 90,000 ticks, before its first header.
    set_text_pts(&mut stream, 3, 90000);
    fs::write(&source, stream).unwrap();
    let cancel = AtomicBool::new(false);
    let mut cfg = Config::default();
    let report = process(&source, None, Action::Inspect, &cfg, &cancel).unwrap();
    assert_eq!(report.services[report.selected.unwrap()].page, 888);
    assert_eq!(report.cues.len(), 2);
    assert!(report
        .services
        .iter()
        .any(|s| s.page == 777 && s.clock_error));
    cfg.page = 777;
    assert!(process(&source, None, Action::Inspect, &cfg, &cancel).is_err());
}

#[test]
fn pcr_fallback_unboxed_text_and_configured_hold_without_clear() {
    let home = Session::new("pcr");
    let source = home.0.join("source.ts");
    let mut stream = fs::read(&source).unwrap();
    let first = stream
        .chunks_exact_mut(188)
        .find(|p| pid(p) == TEXT)
        .unwrap();
    first[11] = 0;
    first[13..18].fill(0xff);
    let clear = stream
        .chunks_exact(188)
        .rposition(|p| pid(p) == TEXT)
        .unwrap();
    stream.drain(clear * 188..(clear + 1) * 188);
    fs::write(&source, stream).unwrap();
    let cfg = Config {
        final_hold_ms: 1750,
        boxes: "all".into(),
        ..Config::default()
    };
    let report = process(
        &source,
        None,
        Action::Inspect,
        &cfg,
        &AtomicBool::new(false),
    )
    .unwrap();
    assert_eq!(report.pcr_fallbacks, 1);
    assert_eq!(report.cues[0].start, 7 * 3003 - 9000);
    assert!(report.cues[0].text.starts_with("TICKER"));
    assert_eq!(report.cues.last().unwrap().end, 112500 + 1750 * 90);
}

#[test]
fn late_page_clear_repeats_timed_text_across_activation_intervals() {
    let home = Session::new("refresh");
    let source = home.0.join("source.ts");
    let dest = home.0.join("subtitles.ts");
    let mut stream = fs::read(&source).unwrap();
    set_text_pts(&mut stream, 4, 202500 + 11 * 90000);
    fs::write(&source, stream).unwrap();
    let cfg = Config {
        page: 888,
        ..Config::default()
    };
    let report = process(
        &source,
        Some(&dest),
        Action::Embed,
        &cfg,
        &AtomicBool::new(false),
    )
    .unwrap();
    let target = report.output_pid.unwrap();
    let embedded = fs::read(&dest).unwrap();
    let docs: Vec<_> = embedded
        .chunks_exact(188)
        .filter(|p| pid(p) == target)
        .flat_map(payload)
        .copied()
        .collect();
    let text = String::from_utf8_lossy(&docs);
    assert_eq!(text.matches("Second</p>").count(), 3);
    assert_eq!(text.matches("end=\"00:00:05.000000\"").count(), 2);
    assert_eq!(text.matches("end=\"00:00:01.000000\"").count(), 2);
}

#[test]
fn local_memory_budget_failure_preserves_output_and_yolo_is_scoped() {
    use disc_library::memory_budget::{enter_local_config, BudgetConfig, Ceiling, ResourceMode};
    let home = Session::new("budget");
    let source = home.0.join("source.ts");
    let dest = home.0.join("keep.srt");
    fs::write(&dest, "existing").unwrap();
    let cancel = AtomicBool::new(false);
    let _local = enter_local_config(BudgetConfig {
        ceiling: Ceiling::Bytes(64),
        ..BudgetConfig::new(ResourceMode::Standard)
    });
    let mut cfg = Config::default();
    let extract = |cfg: &Config| process(&source, Some(&dest), Action::Extract, cfg, &cancel);
    assert!(extract(&cfg).is_err());
    assert_eq!(fs::read_to_string(&dest).unwrap(), "existing");
    cfg.resource_mode = "yolo".into();
    let report = extract(&cfg).unwrap();
    assert_eq!(report.resource_mode, "yolo");
    assert_eq!(report.cues.len(), 2);
    assert!(extract(&Config::default()).is_err());
    assert!(fs::read_to_string(&dest).unwrap().contains("Second"));
}

#[test]
fn failure_after_staging_and_cancellation_never_replace_a_recording() {
    let home = Session::new("safety");
    let source = home.0.join("source.ts");
    let destination = home.0.join("result.ts");
    let mut bytes = fs::read(&source).unwrap();
    let cfg = Config::default();
    let cancel = AtomicBool::new(true);
    fs::write(&destination, b"previous file").unwrap();
    assert!(
        process(&source, Some(&destination), Action::Embed, &cfg, &cancel)
            .unwrap_err()
            .contains("cancelled")
    );
    let cancel = AtomicBool::new(false);
    let alias = home.0.join("alias.ts");
    fs::hard_link(&source, &alias).unwrap();
    assert!(process(&source, Some(&alias), Action::Extract, &cfg, &cancel).is_err());
    assert_eq!(fs::read(&alias).unwrap(), bytes);
    let mut damaged = bytes.clone();
    damaged
        .chunks_exact_mut(188)
        .find(|p| pid(p) == PMT)
        .unwrap()[1] |= 128;
    fs::write(&source, damaged).unwrap();
    assert!(
        process(&source, Some(&destination), Action::Embed, &cfg, &cancel)
            .unwrap_err()
            .contains("program map")
    );
    assert_eq!(fs::read(&destination).unwrap(), b"previous file");
    bytes
        .chunks_exact_mut(188)
        .rev()
        .find(|p| pid(p) == PMT)
        .unwrap()[187] ^= 1;
    fs::write(&source, &bytes).unwrap();
    assert!(
        process(&source, Some(&destination), Action::Embed, &cfg, &cancel)
            .unwrap_err()
            .contains("program map")
    );
    assert_eq!(fs::read(&destination).unwrap(), b"previous file");
    assert!(fs::read_dir(&home.0).unwrap().all(|e| !e
        .unwrap()
        .path()
        .to_string_lossy()
        .ends_with(".part")));
    let no_subs = bytes
        .chunks_exact(188)
        .filter(|p| pid(p) != TEXT)
        .flatten()
        .copied()
        .collect::<Vec<_>>();
    fs::write(&source, no_subs).unwrap();
    assert!(process(&source, Some(&destination), Action::Extract, &cfg, &cancel).is_err());
    assert_eq!(fs::read(&destination).unwrap(), b"previous file");
}

struct Server {
    child: Child,
    port: u16,
    key: String,
}
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}
impl Server {
    fn start(home: &Session) -> Self {
        home.cli(&["--settings-set", "daemon.mcp=true"], true);
        let port = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let child = home
            .command()
            .args(["--serve", &port.to_string()])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut server = Self {
            child,
            port,
            key: String::new(),
        };
        let mut banner = String::new();
        BufReader::new(server.child.stdout.take().unwrap())
            .read_line(&mut banner)
            .unwrap();
        assert!(banner.starts_with("http://127.0.0.1:"), "{banner}");
        server.key = fs::read_to_string(home.0.join("server.key")).unwrap();
        server
    }
    fn rpc(&self, method: &str, params: &str) -> String {
        let body = format!(r#"{{"jsonrpc":"2.0","id":1,"method":"{method}","params":{params}}}"#);
        let mut stream = TcpStream::connect(("127.0.0.1", self.port)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",self.port,self.key.trim(),body.len(),body).unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        let (headers, body) = reply.split_once("\r\n\r\n").unwrap();
        assert!(headers.contains("200"), "{headers}");
        body.to_string()
    }
    fn call(&self, args: &str) -> String {
        self.rpc(
            "tools/call",
            &format!(r#"{{"name":"teletext_subtitles","arguments":{args}}}"#),
        )
    }
}

#[test]
fn served_rpc_discovery_export_scoped_failure_and_recovery() {
    let home = Session::new("rpc");
    let server = Server::start(&home);
    let listing = server.rpc("tools/list", "{}");
    assert!(listing.contains(r#""name":"teletext_subtitles""#));
    let success=server.call(r#"{"source":"source.ts","output":"speech.vtt","format":"vtt","language":"deu","workers":3}"#);
    assert!(
        success.contains(r#""isError":false"#) && success.contains(r#""workers":3"#),
        "{success}"
    );
    let file = home.0.join("speech.vtt");
    let german = fs::read_to_string(&file).unwrap();
    assert!(german.contains("Grüße"));
    let failed = server.call(r#"{"source":"missing.ts","output":"speech.vtt"}"#);
    assert!(
        failed.contains(r#""isError":true"#) && failed.contains("Cannot open"),
        "{failed}"
    );
    assert_eq!(fs::read_to_string(file).unwrap(), german);
    let unrelated = server.rpc(
        "tools/call",
        r#"{"name":"settings_get","arguments":{"key":"teletext_subtitles"}}"#,
    );
    assert!(unrelated.contains(r#""isError":false"#), "{unrelated}");
    let recovered=server.call(r#"{"input":{"action":"embed","source":"source.ts","output":"recovered.ts","output_pid":430,"language":"eng"}}"#);
    assert!(recovered.contains(r#""isError":false"#), "{recovered}");
    verify_embedding(
        &fs::read(home.0.join("source.ts")).unwrap(),
        &fs::read(home.0.join("recovered.ts")).unwrap(),
        430,
    );
}

#[test]
fn level25_and_35_styled_presentation_preserved_across_cli_ttml_embed_and_rpc() {
    let home = Session::new("styled");
    let styled_path = home.0.join("styled.ts");
    let styled_bytes = styled_recording(90000);
    verify_media(&styled_bytes);
    fs::write(&styled_path, &styled_bytes).unwrap();

    // 1. CLI inspect exposes structured line/span presentation metadata.
    let inspect = home.cli(
        &[
            "--teletext-subtitles",
            "inspect",
            r#"{"source":"styled.ts","page":888}"#,
        ],
        true,
    );
    for expected in [
        r##""row":2"##,
        r##""row":20"##,
        r##""color":"#22EEBB""##,
        r##""row_background":"#DD4488""##,
        r##""proportional":true"##,
        r##""bold":true"##,
        r##""italic":true"##,
        r##""underline":true"##,
        r##""size":"double_height""##,
    ] {
        assert!(inspect.contains(expected), "missing {expected} in {inspect}");
    }

    // 2. CLI TTML sidecar preserves per-span colors, custom CLUTs, font style, size, and positioned regions.
    home.cli(
        &[
            "--teletext-subtitles",
            "extract",
            r#"{"source":"styled.ts","page":888,"format":"ttml","output":"styled.ttml"}"#,
        ],
        true,
    );
    let ttml = fs::read_to_string(home.0.join("styled.ttml")).unwrap();
    for expected in [
        r##"ttp:cellResolution="40 24""##,
        r##"tts:color="#22EEBB""##,
        r##"tts:backgroundColor="#DD4488""##,
        r##"tts:color="#FFFF00""##,
        r##"tts:backgroundColor="#0000FF""##,
        r##"tts:color="#00FFFF""##,
        r##"tts:fontFamily="proportionalSansSerif""##,
        r##"tts:fontWeight="bold""##,
        r##"tts:fontStyle="italic""##,
        r##"tts:textDecoration="underline""##,
        r##"tts:fontSize="1c 2c""##,
        r##"tts:displayAlign="before""##,
        r##"tts:displayAlign="after""##,
        r##"<span style="##,
        "TOP TITLE",
        "Alert",
        "Live",
    ] {
        assert!(ttml.contains(expected), "missing {expected} in {ttml}");
    }
    assert!(ttml.matches("<region ").count() == 2, "{ttml}");

    // 3. CLI VTT and SRT preserve non-default color and inline styles.
    home.cli(
        &[
            "--teletext-subtitles",
            "extract",
            r#"{"source":"styled.ts","page":888,"format":"vtt","output":"styled.vtt"}"#,
        ],
        true,
    );
    let vtt = fs::read_to_string(home.0.join("styled.vtt")).unwrap();
    assert!(
        vtt.contains("STYLE\n")
            && vtt.contains("#22EEBB")
            && vtt.contains("<b>")
            && vtt.contains("<i>")
            && vtt.contains("<u>"),
        "{vtt}"
    );

    // 4. CLI DVB TTML embedding preserves full styled TTML inside the transport stream PES segments.
    home.cli(
        &[
            "--teletext-subtitles",
            "embed",
            r#"{"source":"styled.ts","page":888,"output":"styled-embedded.ts","output_pid":440}"#,
        ],
        true,
    );
    let embedded = fs::read(home.0.join("styled-embedded.ts")).unwrap();
    verify_media(&embedded);
    let mut ttml_payloads = Vec::new();
    for p in embedded.chunks_exact(188).filter(|p| pid(p) == 440) {
        ttml_payloads.extend_from_slice(payload(p));
    }
    let embedded_text = String::from_utf8_lossy(&ttml_payloads);
    for expected in [
        r##"ttp:cellResolution="40 24""##,
        r##"tts:color="#22EEBB""##,
        r##"tts:backgroundColor="#DD4488""##,
        r##"tts:fontFamily="proportionalSansSerif""##,
        r##"tts:fontWeight="bold""##,
        r##"tts:fontStyle="italic""##,
        r##"tts:textDecoration="underline""##,
        r##"tts:fontSize="1c 2c""##,
        "TOP TITLE",
        "Alert",
        "Live",
    ] {
        assert!(
            embedded_text.contains(expected),
            "missing {expected} in embedded DVB TTML"
        );
    }

    // 5. Served MCP RPC returns identical styled TTML output and structured inspection.
    let server = Server::start(&home);
    let rpc_res = server.call(
        r#"{"action":"extract","source":"styled.ts","page":888,"format":"ttml","output":"rpc-styled.ttml"}"#,
    );
    assert!(
        rpc_res.contains(r#""isError":false"#) && rpc_res.contains(r#"#22EEBB"#),
        "{rpc_res}"
    );
    assert_eq!(
        fs::read_to_string(home.0.join("rpc-styled.ttml")).unwrap(),
        ttml
    );
}
