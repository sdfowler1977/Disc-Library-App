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
use recording::{recording, AUDIO, PMT, TEXT, VIDEO};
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
