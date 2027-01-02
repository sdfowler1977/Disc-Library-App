//! Real encoded pictures and sound, the installed command surface, a
//! loopback subtitle catalog and an isolated instance of the product server.
#[path = "support/movie_server.rs"]
mod movie_server;

use disc_library::{
    hdr_replay_widgets::{canonical_json, parse_json, Json},
    media_pipeline::{
        aac::AacEncoder,
        aac_lc::decode_audio_with_rate,
        compute::ComputeTopology,
        h264::{BaselineH264Decoder, RealH264Encoder},
        mp4::{self, AudioTrackSpec, Mp4Writer, SubtitleTrackSpec},
        types::{MarkerKind, MarkerSpan, MediaTags, MemoryPolicy},
    },
};
use std::{
    fs::{self, File},
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::Command,
    time::{Duration, Instant},
};

const SRT: &str = "1\r\n00:00:00,125 --> 00:00:00,685\r\nVoilà!\r\n\r\n2\r\n00:00:00,450 --> 00:00:00,875\r\nLine two\r\n\r\n3\r\n00:00:01,201 --> 00:00:01,600\r\nEnd\r\n";
const CATALOG: &str = r#"{"matches":[
    {"id":"wide","title":"Night & Day","year":2024,"language":"fr","release":"Wide","format":"srt","url":"wide.srt"},
    {"id":"other","title":"Night & Day","year":2024,"language":"en","format":"srt","url":"english.srt"},
    {"id":"short","title":"Night & Day","year":2024,"language":"fra","release":"Short","format":"vtt","url":"short.vtt"},
    {"id":"old","title":"Night & Day","year":1998,"language":"fr","format":"srt","url":"old.srt"},
    {"id":"different","title":"Night","year":2024,"language":"fr","format":"srt","url":"different.srt"}
]}"#;

fn standards_reference_entries(guide: &str) -> Result<Vec<&str>, &'static str> {
    let mut lines = guide.lines();
    if !lines.any(|line| line == "## Standards references") {
        return Err("subtitle guide lists its standards references");
    }
    Ok(lines
        .take_while(|line| !line.starts_with("## "))
        .filter(|line| line.starts_with("- "))
        .collect())
}

#[test]
fn subtitle_guide_references_only_published_standards() {
    let guide = include_str!("../docs/subtitle-search.md");
    let entries =
        standards_reference_entries(guide).expect("subtitle guide lists its standards references");
    assert!(!entries.is_empty(), "the standards section is populated");
    assert!(
        entries.iter().all(|line| {
            line.starts_with("- The [ISO ")
                || line.starts_with("- The [ISO/IEC ")
                || line.starts_with("- [RFC ")
                || line.starts_with("- [W3C ")
                || line.starts_with("- [ITU-R ")
                || line.starts_with("- [CTA-708")
        }),
        "the guide references published standards rather than vendor how-to material: {entries:?}"
    );
    assert!(
        guide.contains("ISO/IEC 14496-12:2026")
            && guide.contains("https://www.iso.org/standard/85596.html"),
        "the guide cites the current ISO/IEC 14496-12:2026 edition"
    );
    assert!(
        !guide.contains("83102"),
        "the guide must not link the withdrawn ISO/IEC 14496-12:2022 page"
    );
}

#[test]
fn standards_reference_parser_accepts_both_lf_and_crlf_guides() {
    let lf = "# Guide\n\n## Standards references\n\n- The [ISO 639-2](https://example.invalid)\n- [RFC 5646](https://example.invalid)\n\n## Next\n- ignored\n";
    let crlf = lf.replace('\n', "\r\n");
    let expected = vec![
        "- The [ISO 639-2](https://example.invalid)",
        "- [RFC 5646](https://example.invalid)",
    ];
    assert_eq!(standards_reference_entries(lf).unwrap(), expected);
    assert_eq!(standards_reference_entries(&crlf).unwrap(), expected);
    assert!(standards_reference_entries("# Guide\r\nNo section\r\n").is_err());
}

fn quoted(path: &Path) -> String {
    canonical_json(&Json::Str(path.to_str().unwrap().into()))
}

fn field<'a>(value: &'a Json, name: &str) -> &'a Json {
    let Json::Object(map) = value else {
        panic!("Expected object: {value:?}")
    };
    map.get(name)
        .unwrap_or_else(|| panic!("Missing {name} in {map:?}"))
}
fn string<'a>(value: &'a Json, name: &str) -> &'a str {
    let Json::Str(s) = field(value, name) else {
        panic!("{value:?}")
    };
    s
}
fn results(value: &Json) -> &[Json] {
    let Json::Array(rows) = field(value, "matches") else {
        panic!("{value:?}")
    };
    rows
}

fn movie(path: &Path) {
    let tags = MediaTags {
        title: "Night & Day".into(),
        year: Some(2024),
        genre: Some("Drama".into()),
        ..Default::default()
    };
    let chapters = [MarkerSpan {
        start_ms: 0,
        end_ms: 2000,
        kind: MarkerKind::Chapter,
        label: "Opening".into(),
    }];
    let mut writer = Mp4Writer::create(path, 128, 80, 10, &tags, &chapters).unwrap();
    let mut enc = RealH264Encoder::new(128, 80, 10, 700);
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    writer.set_video_config(enc.avcc_record());
    writer.set_custom_ilst_body(
        [
            mp4::encode_ilst_text(b"\xa9nam", &tags.title),
            mp4::encode_ilst_text(b"\xa9day", "2024-02-01"),
            mp4::encode_ilst_text(b"\xa9gen", "Drama"),
        ]
        .concat(),
    );
    writer.set_color_info(1, 1, 1, false);
    for frame in 0..20 {
        let y: Vec<_> = (0..128 * 80)
            .map(|i| (30 + (i / 128 + i % 128 + frame * 5) % 185) as u8)
            .collect();
        let (picture, _) = enc.encode_yuv420p(
            &topology,
            &y,
            &[110; 2560],
            &[138; 2560],
            frame * 100_000,
            frame == 0,
        );
        writer
            .write_video_sample(&picture.avcc_sample, picture.keyframe)
            .unwrap();
    }
    let aac = AacEncoder::new(48_000, 2, 128);
    let track = writer.add_audio(AudioTrackSpec::aac(
        "Stereo",
        *b"eng",
        48_000,
        2,
        aac.audio_specific_config(),
    ));
    let pcm: Vec<i16> = (0..96000)
        .flat_map(|i| {
            let sample = ((i as f32 * 0.07).sin() * 9000.0) as i16;
            [sample, -sample]
        })
        .collect();
    for packet in aac.encode_pcm(&pcm, 0) {
        writer.write_audio_sample(track, &packet.data).unwrap();
    }
    let existing = writer.add_text_subtitle(SubtitleTrackSpec {
        name: "Original".into(),
        language_iso639_2: *b"eng",
        width: 128,
        height: 80,
        palette_yuv: [0; 64],
        enabled: true,
    });
    writer
        .write_subtitle_sample(existing, 125, 560, b"\x00\x05Hello")
        .unwrap();
    writer.finish().unwrap();
}

struct Library {
    dir: PathBuf,
    source: PathBuf,
    catalog: PathBuf,
}
impl Library {
    fn new(label: &str) -> Self {
        let dir =
            std::env::temp_dir().join(format!("subtitle-library-{label}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let source = dir.join("movie.mp4");
        movie(&source);
        let catalog = dir.join("subtitles.json");
        fs::write(&catalog, CATALOG).unwrap();
        fs::write(dir.join("wide.srt"), SRT).unwrap();
        fs::write(
            dir.join("short.vtt"),
            "WEBVTT\n\n00:00.200 --> 00:00.789\nShort\n",
        )
        .unwrap();
        Self {
            dir,
            source,
            catalog,
        }
    }
    fn cli(&self, args: &[&str], success: bool) -> String {
        let output = Command::new(env!("CARGO_BIN_EXE_disc-library"))
            .env("DISC_LIBRARY_DATA", &self.dir)
            .args(args)
            .output()
            .unwrap();
        let stdout = String::from_utf8(output.stdout).unwrap();
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            output.status.success(),
            success,
            "{args:?} {stdout} {stderr}"
        );
        if success {
            stdout
        } else {
            format!("{stdout}{stderr}")
        }
    }
    fn request(&self, action: &str, fields: &str) -> Json {
        let args = format!(r#"{{"source":{}{fields}}}"#, quoted(&self.source));
        let response = self.cli(&["--subtitle-search", action, &args], true);
        parse_json(&response).unwrap_or_else(|e| panic!("{e}: {response}"))
    }
    fn settings(&self) {
        for value in [
            format!("subtitle_search.service={}", self.catalog.display()),
            "subtitle_search.language=fr".into(),
            "subtitle_search.workers=3".into(),
        ] {
            self.cli(&["--settings-set", &value], true);
        }
    }
}
impl Drop for Library {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.dir).unwrap();
    }
}

fn verify_movie(input: &Path, output: &Path) {
    let before = mp4::read_tracks(input).unwrap();
    let after = mp4::read_tracks(output).unwrap();
    assert_eq!(after.len(), before.len() + 1);
    assert_eq!(before.len(), 3);
    let mut a = File::open(input).unwrap();
    let mut b = File::open(output).unwrap();
    for (old, new) in before.iter().zip(&after) {
        assert_eq!(
            (old.width, old.height, old.timescale),
            (new.width, new.height, new.timescale)
        );
        assert_eq!(old.color_description, new.color_description);
        assert_eq!(old.language, new.language);
        assert_eq!(old.media_start, new.media_start);
        assert_eq!(old.sample_durations, new.sample_durations);
        assert_eq!(old.composition_offsets, new.composition_offsets);
        assert_eq!(old.offsets, new.offsets);
        assert_eq!(old.sizes, new.sizes);
        let mut samples = Vec::new();
        for i in 0..old.sizes.len() {
            let sample = mp4::read_sample(&mut b, new, i).unwrap();
            assert_eq!(mp4::read_sample(&mut a, old, i).unwrap(), sample);
            samples.push(sample);
        }
        if new.is_video() {
            let mut decoder = BaselineH264Decoder::from_avcc(&new.avcc_record).unwrap();
            assert_eq!(samples.len(), 20);
            let mut luma = Vec::new();
            for sample in samples {
                let frame = decoder.decode_avcc_sample(&sample).unwrap();
                assert_eq!((frame.width, frame.height), (128, 80));
                luma.push(frame.y);
            }
            assert_ne!(luma.first(), luma.last());
        } else if new.is_audio() {
            let pcm =
                decode_audio_with_rate(&samples, new.channels as usize, new.sample_rate).unwrap();
            assert!(pcm.len() >= 96000 && pcm.iter().any(|s| s.abs() > 0.001));
        }
    }
    let sub = after.last().unwrap();
    assert_eq!(sub.codec, "tx3g");
    assert_eq!(sub.language, *b"fra");
    assert!(
        !sub.enabled,
        "A new track must not override the original selection"
    );
    assert_eq!(sub.timescale, 1000);
    assert_eq!(sub.sample_durations, [125, 325, 235, 190, 326, 399]);
    for (i, text) in ["", "Voilà!", "Voilà!\nLine two", "Line two", "", "End"]
        .iter()
        .enumerate()
    {
        let raw = mp4::read_sample(&mut b, sub, i).unwrap();
        assert_eq!(u16::from_be_bytes([raw[0], raw[1]]) as usize, text.len());
        assert_eq!(&raw[2..], text.as_bytes());
    }
    assert_eq!(
        mp4::read_chapters(input).unwrap(),
        mp4::read_chapters(output).unwrap()
    );
    assert_eq!(
        mp4::read_mp4_metadata(output).unwrap().title.as_deref(),
        Some("Night & Day")
    );
    assert_eq!(
        disc_library::watch_state::file_duration(input).unwrap(),
        disc_library::watch_state::file_duration(output).unwrap()
    );
    println!("Decoded 20 H.264 pictures and stereo AAC. Existing streams, offsets, durations and chapters preserved. Six timed text intervals verified.");
}

#[test]
fn cli_metadata_selection_sidecar_and_lossless_embedding() {
    let lib = Library::new("delivery");
    let original = fs::read(&lib.source).unwrap();
    lib.settings();
    let search = lib.request("search", "");
    assert_eq!(field(&search, "workers"), &Json::Int(3));
    assert_eq!(field(&search, "year"), &Json::Int(2024));
    assert_eq!(results(&search).len(), 2);
    assert_eq!(string(&results(&search)[1], "id"), "wide");
    let sidecar = lib.source.with_extension("fr.srt");
    assert!(!sidecar.exists());
    let saved = lib.request("download", r#","match_id":"wide","workers":2"#);
    assert_eq!(field(&saved, "workers"), &Json::Int(2));
    assert_eq!(fs::read(&sidecar).unwrap(), SRT.as_bytes());
    let out = lib.dir.join("embedded.mp4");
    let saved = lib.request(
        "download",
        &format!(
            r#","match_id":"wide","delivery":"embed","output":{}"#,
            quoted(&out)
        ),
    );
    assert_eq!(field(&saved, "cues"), &Json::Int(3));
    verify_movie(&lib.source, &out);
    // A second addition must also preserve offsets in a movie whose
    // header is now after the media, including the previously saved cues.
    let extra = lib.dir.join("another.mp4");
    let args = format!(
        r#"{{"source":{},"output":{},"match_id":"short","delivery":"embed"}}"#,
        quoted(&out),
        quoted(&extra)
    );
    lib.cli(&["--subtitle-search", "download", &args], true);
    let tracks = mp4::read_tracks(&extra).unwrap();
    assert_eq!(tracks.len(), 5);
    assert_eq!(tracks[3].sample_durations, [125, 325, 235, 190, 326, 399]);
    let cues = disc_library::subtitle_search::preview_cues(&extra).unwrap();
    assert_eq!(cues[0].text, "Short");
    assert_eq!((cues[0].start_ms, cues[0].end_ms), (200, 789));
    assert_eq!(fs::read(&lib.source).unwrap(), original);
    let none = lib.request("search", r#","language":"ja""#);
    assert_eq!(string(&none, "status"), "no_matches");
    assert!(string(&none, "message").contains("No subtitle matches"));
    assert!(results(&none).is_empty());
}

#[test]
fn invalid_sample_offset_cannot_replace_an_existing_movie() {
    let lib = Library::new("offset");
    lib.settings();
    let output = lib.dir.join("existing.mp4");
    let original = fs::read(&lib.source).unwrap();
    fs::write(&output, &original).unwrap();
    let mut movie = original.clone();
    let offset = movie
        .windows(4)
        .position(|v| v == b"stco" || v == b"co64")
        .unwrap()
        + 12;
    movie[offset..offset + 4].fill(0x7f);
    fs::write(&lib.source, &movie).unwrap();
    let args = format!(
        r#"{{"source":{},"output":{},"match_id":"wide","delivery":"embed","overwrite":true}}"#,
        quoted(&lib.source),
        quoted(&output)
    );
    let failure = lib.cli(&["--subtitle-search", "download", &args], false);
    assert!(failure.contains("sample"), "{failure}");
    assert_eq!(fs::read(&output).unwrap(), original);
    assert_eq!(mp4::read_tracks(&output).unwrap().len(), 3);
    assert!(!fs::read_dir(&lib.dir)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().contains(".tmp-")));
}

#[test]
fn missing_invalid_and_stale_requests_never_change_existing_files() {
    let lib = Library::new("isolation");
    lib.settings();
    let output = lib.dir.join("existing.srt");
    fs::write(&output, "mine").unwrap();
    let input = fs::read(&lib.source).unwrap();
    let broken = lib.dir.join("broken.mp4");
    fs::write(&broken, b"not a video").unwrap();
    let missing = lib.dir.join("missing.mp4");
    for (path, id, extra) in [
        (&missing, "wide", ""),
        (&broken, "wide", ""),
        (&lib.source, "gone", ""),
        (&lib.source, "wide", r#","unexpected":true"#),
        (&lib.source, "wide", r#","max_bytes":12"#),
        (&lib.source, "wide", r#","language":"es""#),
    ] {
        let args = format!(
            r#"{{"source":{},"output":{},"match_id":"{id}","overwrite":true{extra}}}"#,
            quoted(path),
            quoted(&output)
        );
        let err = lib.cli(&["--subtitle-search", "download", &args], false);
        assert!(!err.is_empty());
        assert_eq!(fs::read_to_string(&output).unwrap(), "mine");
    }
    let bad = format!(
        r#"{{"source":{},"output":{},"match_id":"wide","overwrite":true}}"#,
        quoted(&lib.source),
        quoted(&output)
    );
    fs::write(lib.dir.join("wide.srt"), "failed").unwrap();
    lib.cli(&["--subtitle-search", "download", &bad], false);
    assert_eq!(fs::read_to_string(&output).unwrap(), "mine");
    fs::write(&lib.catalog, CATALOG.replace("wide.srt", "../outside.srt")).unwrap();
    assert!(lib
        .cli(&["--subtitle-search", "download", &bad], false)
        .contains("relative"));
    fs::write(&lib.catalog, CATALOG).unwrap();
    fs::write(lib.dir.join("wide.srt"), SRT).unwrap();
    let same = format!(
        r#"{{"source":{0},"output":{0},"match_id":"wide","delivery":"embed","overwrite":true}}"#,
        quoted(&lib.source)
    );
    lib.cli(&["--subtitle-search", "download", &same], false);
    assert_eq!(fs::read(&lib.source).unwrap(), input);
    lib.cli(&["--subtitle-search", "download", &bad], true);
    assert_eq!(fs::read_to_string(&output).unwrap(), SRT);
    assert!(!fs::read_dir(&lib.dir)
        .unwrap()
        .flatten()
        .any(|f| f.file_name().to_string_lossy().contains(".tmp-")));
}

fn rpc(port: u16, key: &str, name: &str, args: &str) -> Json {
    let body = format!(
        r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{name}","arguments":{args}}}}}"#
    );
    let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    write!(socket,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {key}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
    let mut response = String::new();
    socket.read_to_string(&mut response).unwrap();
    let reply = parse_json(response.split_once("\r\n\r\n").unwrap().1).unwrap();
    field(&reply, "result").clone()
}

#[test]
fn served_rpc_download_and_scoped_failure_leave_library_ready() {
    let lib = Library::new("rpc");
    lib.settings();
    movie_server::enable_mcp_settings(&lib.dir);
    let (_server, port, key) = movie_server::start_serve(&lib.dir);
    let source = quoted(&lib.source);
    let result = rpc(
        port,
        &key,
        "subtitle_search",
        &format!(
            r#"{{"input":{{"action":"search","source":{source},"workers":513,"identity":"off"}}}}"#
        ),
    );
    assert_eq!(field(&result, "isError"), &Json::Bool(false), "{result:?}");
    assert_eq!(results(field(&result, "structuredContent")).len(), 2);
    assert_eq!(
        field(field(&result, "structuredContent"), "workers"),
        &Json::Int(513)
    );
    assert_eq!(
        field(field(&result, "structuredContent"), "moviehash"),
        &Json::Null
    );
    let dest = lib.dir.join("chosen.vtt");
    fs::write(&dest, "previous").unwrap();
    let download = |path: &Path| {
        rpc(
            port,
            &key,
            "subtitle_search",
            &format!(
                r#"{{"action":"download","source":{},"match_id":"short","output":{},"overwrite":true}}"#,
                quoted(path),
                quoted(&dest)
            ),
        )
    };
    let failed = download(&lib.dir.join("deleted.mp4"));
    assert_eq!(field(&failed, "isError"), &Json::Bool(true));
    assert_eq!(fs::read_to_string(&dest).unwrap(), "previous");
    let check = rpc(port, &key, "library_catalog", r#"{"action":"status"}"#);
    assert_eq!(field(&check, "isError"), &Json::Bool(false));
    let ok = download(&lib.source);
    assert_eq!(field(&ok, "isError"), &Json::Bool(false), "{ok:?}");
    assert_eq!(
        fs::read(&dest).unwrap(),
        fs::read(lib.dir.join("short.vtt")).unwrap()
    );
    let connection = lib.dir.join("connection");
    fs::write(&connection, format!("127.0.0.1:{port}\n{key}\n")).unwrap();
    let args = format!(r#"{{"source":{source},"action":"search","language":"de"}}"#);
    let empty = lib.cli(
        &[
            "--studio",
            connection.to_str().unwrap(),
            "subtitle_search",
            &args,
        ],
        true,
    );
    assert!(empty.contains("no_matches"), "{empty}");
}

fn response(listener: &TcpListener, data: &str, extra: usize) -> String {
    respond_after(listener, data, extra, || false)
}

fn respond_after(
    listener: &TcpListener,
    data: &str,
    extra: usize,
    received: impl FnOnce() -> bool,
) -> String {
    let until = Instant::now() + Duration::from_secs(40);
    let mut stream = loop {
        match listener.accept() {
            Ok((socket, _)) => break socket,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < until => {
                std::thread::sleep(Duration::from_millis(5))
            }
            Err(e) => panic!("subtitle request: {e}"),
        }
    };
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(&stream);
    let mut first = String::new();
    reader.read_line(&mut first).unwrap();
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header).unwrap() == 0 || header == "\r\n" {
            break;
        }
    }
    let disconnect_expected = received();
    let write_result = write!(
        stream,
        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{data}",
        data.len() + extra
    );
    if let Err(error) = write_result {
        assert!(
            disconnect_expected
                && matches!(
                    error.kind(),
                    std::io::ErrorKind::BrokenPipe
                        | std::io::ErrorKind::ConnectionAborted
                        | std::io::ErrorKind::ConnectionReset
                ),
            "subtitle response write failed without an expected cancellation: {error}"
        );
    }
    first
}

#[test]
fn cancellation_during_download_preserves_an_existing_movie() {
    use disc_library::subtitle_search::{run, Download, Request};
    use std::sync::atomic::{AtomicBool, Ordering};
    let lib = Library::new("cancel");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}/search", listener.local_addr().unwrap());
    let original = fs::read(&lib.source).unwrap();
    let output = lib.source.with_extension("fr.mp4");
    fs::write(&output, &original).unwrap();
    let cancel = AtomicBool::new(false);
    let request = Request {
        source: &lib.source,
        service: &endpoint,
        online: true,
        title: None,
        year: None,
        language: "fr",
        identity: "prefer",
        workers: 0,
        resource_mode: "auto",
        timeout_ms: 15000,
        max_bytes: 0,
        download: Some(Download {
            match_id: "wide",
            embed: true,
            output: Some(&output),
            overwrite: true,
        }),
    };
    std::thread::scope(|scope| {
        let server = scope.spawn(|| {
            response(&listener, CATALOG, 0);
            respond_after(&listener, SRT, 0, || {
                cancel.store(true, Ordering::Release);
                true
            })
        });
        let error = run(&request, &cancel).unwrap_err();
        assert!(error.contains("cancelled"), "{error}");
        assert_eq!(server.join().unwrap(), "GET /wide.srt HTTP/1.1\r\n");
    });
    assert_eq!(fs::read(&output).unwrap(), original);
    assert_eq!(fs::read(&lib.source).unwrap(), original);
}

#[test]
fn online_search_checks_file_identity_and_downloads_only_selected_release() {
    let lib = Library::new("online");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}/find", listener.local_addr().unwrap());
    let offline = format!(
        r#"{{"source":{},"service":"{endpoint}"}}"#,
        quoted(&lib.source)
    );
    assert!(lib
        .cli(&["--subtitle-search", "search", &offline], false)
        .contains("disabled"));
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    let local = lib.request(
        "search",
        &format!(
            r#","service":{},"language":"fr","resource_mode":"yolo""#,
            quoted(&lib.catalog)
        ),
    );
    assert_eq!(
        field(&local, "workers"),
        &Json::Int(disc_library::memory_budget::host_cpu_cores() as i64)
    );
    let hash = string(&local, "moviehash");
    let exact = CATALOG.replace(
        r#""id":"wide""#,
        &format!(r#""id":"wide","moviehash":"{hash}""#),
    );
    let service = std::thread::spawn(move || {
        let first = response(&listener, &exact, 0);
        let second = response(&listener, &exact, 0);
        let download = response(&listener, SRT, 0);
        let strict = response(&listener, &exact, 0);
        let without_hash = response(&listener, &exact, 0);
        (first, second, download, strict, without_hash)
    });
    let query = format!(
        r#","online":true,"service":"{endpoint}","title":"Night & Day","year":2024,"language":"fr","resource_mode":"yolo","workers":47"#
    );
    let search = lib.request("search", &query);
    assert_eq!(field(&search, "workers"), &Json::Int(47));
    assert_eq!(results(&search).len(), 2);
    assert_eq!(string(&results(&search)[0], "id"), "wide");
    assert_eq!(field(&results(&search)[0], "exact_file"), &Json::Bool(true));
    assert!(!lib.source.with_extension("fr.srt").exists());
    lib.request("download", &format!(r#"{query},"match_id":"wide""#));
    assert_eq!(
        fs::read(lib.source.with_extension("fr.srt")).unwrap(),
        SRT.as_bytes()
    );
    assert_eq!(
        results(&lib.request("search", &format!(r#"{query},"identity":"require""#))).len(),
        1
    );
    lib.request("search", &format!(r#"{query},"identity":"off""#));
    let (first, second, download, strict, without_hash) = service.join().unwrap();
    assert_eq!(first, second);
    assert_eq!(first, strict);
    assert!(
        first.contains("title=Night%20%26%20Day&language=fr&year=2024"),
        "{first}"
    );
    assert!(first.contains(&format!("moviehash={}", hash.replace(':', "%3A"))));
    assert!(first.contains(&format!(
        "moviebytesize={}",
        lib.source.metadata().unwrap().len()
    )));
    assert_eq!(download, "GET /wide.srt HTTP/1.1\r\n");
    assert!(!without_hash.contains("moviehash") && !without_hash.contains("moviebytesize"));
}

#[test]
fn the_language_tag_follows_the_rfc_5646_subtag_grammar() {
    let lib = Library::new("grammar");
    lib.settings();
    // RFC 5646 §2.1 accepts standard langtag (2*3 / 4 / 5*8 letter primary
    // subtags), standalone private-use tags, grandfathered tags, and
    // underscore-separated tags as a documented input convenience.
    for language in [
        "english",
        "qaaa",
        "zh-cmn-Hans-CN",
        "es-419",
        "en-US-u-ca-gregory-x-local",
        "x-local",
        "i-klingon",
        "en-GB-oed",
        "zh-min-nan",
        "ZH_Hant",
    ] {
        let search = lib.request("search", &format!(r#","language":"{language}""#));
        assert_eq!(string(&search, "status"), "no_matches", "{language}");
    }
    // Invalid primary subtags (such as 1-letter `e` or digits `12`) and
    // malformed RFC 5646 tags must be refused.
    for invalid in ["e", "12", "abcdefghi", "i-unknown", "en-a-bb-a-cc", "x"] {
        let args = format!(
            r#"{{"source":{},"language":"{invalid}"}}"#,
            quoted(&lib.source)
        );
        let error = lib.cli(&["--subtitle-search", "search", &args], false);
        assert!(error.contains("language"), "{invalid}: {error}");
    }
}

#[test]
fn an_explicit_response_limit_applies_exactly() {
    let lib = Library::new("limit");
    lib.settings();
    let size = fs::metadata(&lib.catalog).unwrap().len();
    // A positive limit is the caller's own setting and applies exactly: the
    // catalog is read at its own size and refused one byte below it.
    let search = lib.request("search", &format!(r#","max_bytes":{size}"#));
    assert_eq!(results(&search).len(), 2);
    let args = format!(
        r#"{{"source":{},"max_bytes":{}}}"#,
        quoted(&lib.source),
        size - 1
    );
    let error = lib.cli(&["--subtitle-search", "search", &args], false);
    assert!(error.contains("response size limit"), "{error}");
}

#[test]
fn network_failure_and_cross_origin_result_preserve_destination() {
    let lib = Library::new("truncation");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}/search", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        response(&listener, CATALOG, 0);
        response(&listener, SRT, 20);
        response(
            &listener,
            &CATALOG.replace("wide.srt", "https://example.invalid/wide.srt"),
            0,
        );
    });
    let target = lib.source.with_extension("fr.srt");
    fs::write(&target, b"old").unwrap();
    let args = format!(
        r#"{{"source":{},"online":true,"service":"{endpoint}","language":"fr","match_id":"wide","overwrite":true}}"#,
        quoted(&lib.source)
    );
    for reason in ["Incomplete", "origin"] {
        let error = lib.cli(&["--subtitle-search", "download", &args], false);
        assert!(error.contains(reason), "{error}");
        assert_eq!(fs::read(&target).unwrap(), b"old");
    }
    server.join().unwrap();
}
