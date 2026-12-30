//! Exercise the installed request surface, including an isolated loopback server.
//! Both encoder and decoder, speech samples and wire reader belong to this workspace.
#[path = "support/moment_media.rs"]
mod media;
use disc_library::hdr_replay_widgets::{canonical_json, parse_json, Json};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    time::Duration,
};

struct Home(PathBuf);
impl Home {
    fn new(label: &str) -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("bloat/tmp")
            .join(format!(
                "moments-{label}-{}-{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
        fs::create_dir_all(dir.join("media")).unwrap();
        media::cpu_settings(&dir);
        Self(dir)
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join("media").join(name)
    }
    fn command(&self) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        command.env("DISC_LIBRARY_DATA", &self.0);
        command
    }
    fn cli(&self, action: &str, request: &str) -> Json {
        let mut command = self.command();
        command.arg("--archive-moment-search");
        if !action.is_empty() {
            command.arg(action);
        }
        let out = command.arg(request).output().unwrap();
        assert!(
            out.status.success(),
            "{request}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        parse_json(std::str::from_utf8(&out.stdout).unwrap()).unwrap()
    }
    fn refused(&self, request: &str) {
        let out = self
            .command()
            .args(["--archive-moment-search", request])
            .output()
            .unwrap();
        assert!(!out.status.success(), "unexpected success on {request}");
        assert!(!out.stderr.is_empty() || !out.stdout.is_empty());
    }
}
impl Drop for Home {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn field<'a>(v: &'a Json, key: &str) -> &'a Json {
    let Json::Object(obj) = v else {
        panic!("expected object for {key}, got {v:?}")
    };
    obj.get(key)
        .unwrap_or_else(|| panic!("missing {key} in {v:?}"))
}
fn list(v: &Json) -> &[Json] {
    let Json::Array(a) = v else {
        panic!("missing list {v:?}")
    };
    a
}
fn quote(p: &Path) -> String {
    canonical_json(&Json::Str(p.to_str().unwrap().into()))
}
fn num(v: &Json, key: &str) -> i64 {
    let Json::Int(i) = field(v, key) else {
        panic!("missing {key}")
    };
    *i
}
fn value(v: &Json, key: &str) -> String {
    let Json::Str(s) = field(v, key) else {
        panic!("missing {key}")
    };
    s.clone()
}

#[test]
fn cli_movie_pixels_embedded_dialogue_seek_and_atomic_failure() {
    let home = Home::new("sequence");
    let source = home.file("take.mov");
    media::movie(&source);
    let original = fs::read(&source).unwrap();
    let request = format!(r#"{{"source":{},"workers":3}}"#, quote(&source));
    let report = home.cli("index", &request);
    assert_eq!(num(&report, "sources"), 1);
    assert_eq!(num(&report, "workers"), 3);
    assert_eq!(num(&report, "active_workers"), 3);
    let counts = field(&report, "counts");
    assert!(num(counts, "visual") >= 3, "{report:?}");
    assert_eq!(num(counts, "ocr"), 1, "{report:?}");
    assert!(num(counts, "speech") > 0);
    let search = home.cli(
        "",
        r#"{"query":"a red scene then ocr:exit then speech:\"all aboard\" then visual:blue"}"#,
    );
    assert_eq!(num(&search, "reused"), 1);
    assert_eq!(num(&search, "total"), 1, "{search:?}");
    let hit = &list(field(&search, "results"))[0];
    let steps = list(field(hit, "events"));
    assert_eq!(
        steps
            .iter()
            .map(|step| num(step, "start_ms"))
            .collect::<Vec<_>>(),
        [0, 500, 1075, 1250]
    );
    assert_eq!(value(&steps[1], "text"), "EXIT");
    assert_eq!(value(&steps[2], "evidence"), "embedded");
    let found = home.cli(
        "search",
        r#"{"query":"ocr:EXIT","start_ms":630,"end_ms":990}"#,
    );
    let row = &list(field(&found, "results"))[0];
    assert_eq!((num(row, "start_ms"), num(row, "end_ms")), (630, 990));
    let jump = home.cli("", &canonical_json(field(row, "jump")));
    assert_eq!(num(&jump, "timestamp_ms"), 630);
    assert_eq!(num(&jump, "frame"), 2);
    assert_eq!(num(&jump, "decoded_ms"), 500);
    assert_eq!((num(&jump, "width"), num(&jump, "height")), (160, 80));
    assert!(value(&jump, "description").contains("EXIT"));
    let reverse = home.cli("search", r#"{"query":"blue then red"}"#);
    assert_eq!(num(&reverse, "total"), 0);
    let index = PathBuf::from(value(&report, "index"));
    let snapshot = fs::read(&index).unwrap();
    let invalid = home.file("bad.mp4");
    fs::write(&invalid, b"not a movie").unwrap();
    for request in [
        format!(r#"{{"action":"index","root":{}}}"#, quote(&home.file(""))),
        format!(
            r#"{{"action":"jump","source":{},"timestamp_ms":2000}}"#,
            quote(&source)
        ),
        r#"{"action":"index","source":"absent.mp4"}"#.into(),
        r#"{"query":"hello ->"}"#.into(),
        r#"{"query":"hello","order":"random"}"#.into(),
        r#"{"query":"hello","workers":-1}"#.into(),
        r#"{"query":"hello","ocr_language":"unknown"}"#.into(),
        r#"{"query":"hello","start_ms":300,"end_ms":300}"#.into(),
        r#"{"query":"hello","workers":1,"workers":4}"#.into(),
        r#"{"query":"hello","visual":false,"speech":false,"ocr":false}"#.into(),
        r#"{"query":"hello","unsupported":1}"#.into(),
    ] {
        home.refused(&request);
        assert_eq!(snapshot, fs::read(&index).unwrap());
    }
    assert_eq!(original, fs::read(&source).unwrap());
    let writer = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(index.with_extension("lock"))
        .unwrap();
    writer.try_lock().unwrap();
    home.refused(&format!(
        r#"{{"action":"reindex","source":{}}}"#,
        quote(&source)
    ));
    assert_eq!(
        num(&home.cli("search", r#"{"query":"ocr:exit"}"#), "total"),
        1
    );
    drop(writer);
    assert_eq!(snapshot, fs::read(&index).unwrap());
    fs::write(&index, &snapshot[..snapshot.len() - 1]).unwrap();
    home.refused(r#"{"query":"red"}"#);
    assert_eq!(num(&home.cli("reindex", &request), "analyzed"), 1);
    assert_eq!(snapshot, fs::read(&index).unwrap());
}

#[test]
fn cli_scope_incremental_refresh_order_and_catalog() {
    let home = Home::new("scope");
    let folder = home.file("");
    let nested = home.file("nested");
    let first = home.file("take.mov");
    let second = nested.join("another.mov");
    media::movie(&first);
    fs::create_dir(&nested).unwrap();
    fs::copy(&first, &second).unwrap();
    let captions = first.with_extension("vtt");
    fs::write(
        &captions,
        "WEBVTT\n\n00:00.250 --> 00:00.420\nEarly bird\n\n00:01.550 --> 00:01.900\nLate bird\n",
    )
    .unwrap();
    let index = home.0.join("index");
    let flags = format!(
        r#""root":{},"directory":{},"extensions":"mov","workers":2"#,
        quote(&folder),
        quote(&index)
    );
    let scoped = home.cli(
        "search",
        &format!(r#"{{{flags},"recursive":false,"query":"ocr:exit"}}"#),
    );
    assert_eq!(num(&scoped, "sources"), 1);
    let all = home.cli("search", &format!(r#"{{{flags},"query":"ocr:exit"}}"#));
    assert_eq!(
        (
            num(&all, "total"),
            num(&all, "reused"),
            num(&all, "analyzed")
        ),
        (2, 1, 1)
    );
    let order = home.cli(
        "search",
        &format!(r#"{{{flags},"query":"speech:bird","order":"latest","limit":1}}"#),
    );
    assert_eq!(num(&order, "total"), 2);
    assert_eq!(num(&list(field(&order, "results"))[0], "start_ms"), 1550);
    let offset = home.cli(
        "search",
        &format!(r#"{{{flags},"query":"bird","order":"latest","limit":1,"offset":1}}"#),
    );
    assert_eq!(num(&list(field(&offset, "results"))[0], "start_ms"), 250);
    fs::write(
        &captions,
        "WEBVTT\n\n00:00.740 --> 00:01.100\nGreen lantern\n",
    )
    .unwrap();
    let changed = home.cli("search", &format!(r#"{{{flags},"query":"lantern"}}"#));
    assert_eq!((num(&changed, "total"), num(&changed, "analyzed")), (1, 1));
    let disabled = home.cli(
        "search",
        &format!(r#"{{{flags},"query":"ocr:exit","ocr":false}}"#),
    );
    assert_eq!(num(&disabled, "total"), 0);
    let out = home
        .command()
        .args([
            "--library-catalog",
            &format!(
                r#"{{"action":"scan","root":{},"digest":false}}"#,
                quote(&folder)
            ),
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let catalog = home.cli("index", r#"{"workers":1}"#);
    assert_eq!(num(&catalog, "sources"), 2);
    let wide = home.cli("search", r#"{"query":"red","workers":777}"#);
    assert_eq!(num(&wide, "workers"), 777);
    assert_eq!(num(&wide, "total"), 2);
}

struct Server(Child, u16, String);
impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}
impl Server {
    fn start(home: &Home) -> Self {
        let port = TcpListener::bind(("127.0.0.1", 0))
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
        let mut server = Self(child, port, String::new());
        let mut line = String::new();
        BufReader::new(server.0.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        assert!(line.contains("/mcp"), "{line}");
        server.2 = fs::read_to_string(home.0.join("server.key"))
            .unwrap()
            .trim()
            .to_owned();
        server
    }
    fn post(&self, body: &str) -> String {
        let mut stream = TcpStream::connect(("127.0.0.1", self.1)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(120)))
            .unwrap();
        write!(stream,"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",self.1,self.2,body.len()).unwrap();
        let mut data = String::new();
        stream.read_to_string(&mut data).unwrap();
        data.split_once("\r\n\r\n").unwrap().1.to_owned()
    }
    fn rpc(&self, method: &str, params: &str) -> Json {
        let body = format!(r#"{{"jsonrpc":"2.0","method":"{method}","params":{params},"id":8}}"#);
        let parsed = parse_json(&self.post(&body)).unwrap();
        field(&parsed, "result").clone()
    }
    fn call(&self, body: &str) -> Json {
        self.rpc(
            "tools/call",
            &format!(r#"{{"name":"archive_moment_search","arguments":{body}}}"#),
        )
    }
}

#[test]
fn served_cancel_during_refresh_preserves_the_last_published_index() {
    let home = Home::new("cancel");
    let source = home.file("original.mov");
    media::movie(&source);
    let prior = home.cli("index", &format!(r#"{{"source":{}}}"#, quote(&source)));
    let bytes = fs::read(value(&prior, "index")).unwrap();
    let destination = home.0.join("selection");
    fs::create_dir(&destination).unwrap();
    let snapshot = destination.join("moments.index");
    fs::write(&snapshot, &bytes).unwrap();
    for n in 0..8 {
        fs::copy(&source, home.file(&format!("clip-{n}.mov"))).unwrap();
    }
    let server = Server::start(&home);
    let body = format!(
        r#"{{"action":"reindex","directory":{},"root":{},"workers":1}}"#,
        quote(&destination),
        quote(&home.file(""))
    );
    std::thread::scope(|scope| {
        let task = scope.spawn(|| server.call(&body));
        // Wait for this request to actually enter the writer before signalling.
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        while !destination.join("moments.lock").exists() {
            assert!(!task.is_finished() && std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(server
            .post(
                r#"{"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":8}}"#
            )
            .is_empty());
        let reply = task.join().unwrap();
        assert_eq!(field(&reply, "isError"), &Json::Bool(true), "{reply:?}");
        assert!(value(&list(field(&reply, "content"))[0], "text")
            .to_lowercase()
            .contains("cancel"));
    });
    assert_eq!(bytes, fs::read(&snapshot).unwrap());
    let next = server.call(&format!(
        r#"{{"directory":{},"query":"ocr:exit"}}"#,
        quote(&destination)
    ));
    assert_eq!(num(field(&next, "structuredContent"), "total"), 1);
}

#[test]
fn served_rpc_returns_the_same_moments_and_recovers_after_a_scoped_error() {
    let home = Home::new("rpc");
    let path = home.file("reel.mov");
    media::movie(&path);
    let server = Server::start(&home);
    let tools = server.rpc("tools/list", "{}");
    let tool = list(field(&tools, "tools"))
        .iter()
        .find(|t| value(t, "name") == "archive_moment_search")
        .unwrap();
    let schema = field(tool, "inputSchema");
    assert_eq!(field(schema, "additionalProperties"), &Json::Bool(false));
    let widget = parse_json(include_str!(
        "../design/widgets/widget.disc-library.operations.dzv3"
    ))
    .unwrap();
    let controls = field(field(&widget, "controls"), "archive_moment_search");
    for spec in list(field(controls, "fields")) {
        let Json::Str(spec) = spec else { panic!() };
        field(field(schema, "properties"), spec.split(':').next().unwrap());
    }
    let request = format!(
        r#"{{"source":{},"query":"ocr:exit then speech:aboard","workers":2}}"#,
        quote(&path)
    );
    let response = server.call(&request);
    assert_eq!(
        field(&response, "isError"),
        &Json::Bool(false),
        "{response:?}"
    );
    let hit = &list(field(field(&response, "structuredContent"), "results"))[0];
    assert_eq!(num(hit, "start_ms"), 500);
    assert_eq!(num(hit, "end_ms"), 1395);
    for invalid in [
        r#"{"action":"index","source":"missing.mp4"}"#,
        r#"{"query":"red","typo":1}"#,
    ] {
        assert_eq!(field(&server.call(invalid), "isError"), &Json::Bool(true));
    }
    let jump = server.call(&format!(
        r#"{{"input":{}}}"#,
        canonical_json(field(hit, "jump"))
    ));
    assert_eq!(num(field(&jump, "structuredContent"), "frame"), 2);
    assert_eq!(
        field(&server.call(&request), "structuredContent"),
        &home.cli("", &request)
    );
    let other = server.rpc(
        "tools/call",
        r#"{"name":"memory_budget","arguments":{"action":"status"}}"#,
    );
    assert_eq!(field(&other, "isError"), &Json::Bool(false));
}

fn wave(path: &Path, rate: u32, channels: usize, samples: &[f32]) {
    let size = samples.len() as u32 * 2;
    let mut data = Vec::from(b"RIFF");
    data.extend((size + 36).to_le_bytes());
    data.extend(b"WAVEfmt ");
    data.extend(16u32.to_le_bytes());
    data.extend(1u16.to_le_bytes());
    data.extend((channels as u16).to_le_bytes());
    data.extend(rate.to_le_bytes());
    data.extend((rate * channels as u32 * 2).to_le_bytes());
    data.extend((channels as u16 * 2).to_le_bytes());
    data.extend(16u16.to_le_bytes());
    data.extend(b"data");
    data.extend(size.to_le_bytes());
    for sample in samples {
        data.extend(((sample.clamp(-1., 1.) * 32767.).round() as i16).to_le_bytes());
    }
    fs::write(path, data).unwrap();
}

#[test]
fn cli_uncaptioned_voice_spoken_examples_snapshot_and_settings() {
    let home = Home::new("voice");
    let vocabulary = home.0.join("phrases");
    fs::create_dir(&vocabulary).unwrap();
    let track = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(include_bytes!(
        "fixtures/spoken_language/english_speech.mp3"
    ))
    .unwrap();
    let rate = track.sample_rate;
    let channels = track.channels;
    let second = rate as usize * channels;
    let phrase = &track.samples[second..3 * second];
    wave(
        &vocabulary.join("field_recording.wav"),
        rate,
        channels,
        phrase,
    );
    let source = home.file("interview.wav");
    let mut samples = vec![0.; second];
    samples.extend(phrase.iter().map(|s| s * 0.8));
    samples.resize(4 * second, 0.);
    wave(&source, rate, channels, &samples);
    fs::write(home.0.join("studio.json"),
        r#"{"overrides":{"archive_moment_search.order":"latest","archive_moment_search.workers":3}}"#).unwrap();
    let report = home.cli(
        "index",
        &format!(
            r#"{{"source":{},"captions":false,"vocabulary":{},"speech_confidence":0.9}}"#,
            quote(&source),
            quote(&vocabulary)
        ),
    );
    assert_eq!(num(&report, "workers"), 3);
    let snapshot = PathBuf::from(value(&report, "index"));
    let original = fs::read(&snapshot).unwrap();
    let result = home.cli(
        "search",
        r#"{"query":"speech:field recording","workers":2}"#,
    );
    assert_eq!(num(&result, "workers"), 2);
    assert_eq!(value(&result, "order"), "latest");
    assert_eq!(num(&result, "reused"), 1, "{result:?}");
    assert_eq!(num(&result, "total"), 1, "{result:?}");
    let hit = &list(field(&result, "results"))[0];
    assert!((900..2500).contains(&num(hit, "start_ms")), "{hit:?}");
    assert!(num(hit, "end_ms") <= 3100);
    assert_eq!(
        value(&list(field(hit, "events"))[0], "evidence"),
        "acoustic match"
    );
    let jump = home.cli("", &canonical_json(field(hit, "jump")));
    assert_eq!(
        num(&jump, "sample"),
        num(hit, "start_ms") * i64::from(rate) / 1000
    );
    let voice = home.cli("", r#"{"query":"speech:voice","order":"earliest"}"#);
    assert_eq!(value(&voice, "order"), "earliest");
    assert!(num(&voice, "total") > 0);
    assert_eq!(
        num(
            &home.cli("", r#"{"query":"speech:voice","end_ms":700}"#),
            "total"
        ),
        0
    );
    assert_eq!(
        num(
            &home.cli("", r#"{"query":"speech:field","speech":false}"#),
            "total"
        ),
        0
    );
    assert_eq!(original, fs::read(&snapshot).unwrap());
}

#[test]
fn named_picture_examples_refresh_and_search_does_not_evict_other_titles() {
    let home = Home::new("examples");
    let folder = home.0.join("examples");
    fs::create_dir(&folder).unwrap();
    let picture = folder.join("station_platform.ppm");
    let write_color = |pixel: [u8; 3]| {
        let mut data = b"P6\n60 36\n255\n".to_vec();
        data.extend(pixel.repeat(60 * 36));
        fs::write(&picture, data).unwrap();
    };
    write_color([255, 0, 0]);
    let first = home.file("one.mov");
    media::movie(&first);
    fs::copy(&first, home.file("two.mov")).unwrap();
    let request = format!(
        r#"{{"root":{},"vocabulary":{},"visual_confidence":0.9,"speech":false}}"#,
        quote(&home.file("")),
        quote(&folder)
    );
    let index = home.cli("index", &request);
    assert_eq!(num(&index, "analyzed"), 2);
    let find = || home.cli("", r#"{"query":"visual:station platform then ocr:exit"}"#);
    let hits = find();
    assert_eq!(num(&hits, "total"), 2, "{hits:?}");
    let event = &list(field(&list(field(&hits, "results"))[0], "events"))[0];
    assert_eq!(value(event, "evidence"), "picture match");
    assert_eq!(num(event, "start_ms"), 0);
    assert_eq!(num(event, "end_ms"), 500);
    write_color([0, 0, 255]);
    assert_eq!(num(&home.cli("index", &request), "analyzed"), 2);
    assert_eq!(num(&find(), "total"), 0);
    let scoped = home.cli(
        "search",
        &format!(r#"{{"source":{},"query":"red"}}"#, quote(&first)),
    );
    assert_eq!(num(&scoped, "sources"), 1);
    assert_eq!(num(&home.cli("", r#"{"query":"red"}"#), "sources"), 2);
    let file = PathBuf::from(value(&index, "index"));
    let bytes = fs::read(&file).unwrap();
    fs::write(
        first.with_extension("srt"),
        "1\n00:00:00,000 --> 00:00:00,300\nHere\n",
    )
    .unwrap();
    home.refused(r#"{"query":"red"}"#);
    assert_eq!(bytes, fs::read(file).unwrap());
    let updated = home.cli(
        "search",
        &format!(r#"{{"source":{},"query":"speech:here"}}"#, quote(&first)),
    );
    assert_eq!(num(&updated, "total"), 1);
}

#[test]
fn cli_natural_language_conditioned_image_video_audio_and_ai_peer() {
    let home = Home::new("semantic-conditioned");
    let source = home.file("archive.mov");
    media::movie(&source);

    // 1. Index once in Native mode (no AI provider configured).
    let indexed = home.cli("index", &format!(r#"{{"source":{}}}"#, quote(&source)));
    assert_eq!(num(&indexed, "analyzed"), 1);
    assert_eq!(value(field(&indexed, "ai"), "status"), "unavailable");

    let index_file = PathBuf::from(value(&indexed, "index"));
    let snapshot = fs::read(&index_file).unwrap();

    // 2. Open-vocabulary natural-language queries (cross-modal OCR cue, speech cue, overlap, negation).
    let sign = home.cli("search", r#"{"query":"sign reading exit"}"#);
    assert_eq!(num(&sign, "reused"), 1);
    assert_eq!(num(&sign, "total"), 1, "{sign:?}");
    assert_eq!(
        value(&list(field(&list(field(&sign, "results"))[0], "events"))[0], "channel"),
        "ocr"
    );

    let overlap = home.cli("search", r#"{"query":"visual:black while ocr:exit"}"#);
    assert_eq!(num(&overlap, "total"), 1, "{overlap:?}");

    let negated = home.cli("search", r#"{"query":"visual:red without blue"}"#);
    assert_eq!(num(&negated, "total"), 1, "{negated:?}");

    // 3. Search-time image-conditioned retrieval directly against the stored index (no reindex).
    let red_ref = home.0.join("red_ref.ppm");
    let mut ppm = b"P6\n40 24\n255\n".to_vec();
    ppm.extend([240u8, 10, 10].repeat(40 * 24));
    fs::write(&red_ref, ppm).unwrap();
    let img_only = home.cli(
        "search",
        &format!(
            r#"{{"reference_image":{},"visual_confidence":0.85}}"#,
            quote(&red_ref)
        ),
    );
    assert_eq!(num(&img_only, "reused"), 1);
    assert_eq!(num(&img_only, "total"), 1, "{img_only:?}");
    let img_hit = &list(field(&img_only, "results"))[0];
    assert_eq!(num(img_hit, "start_ms"), 0);
    assert_eq!(
        value(&list(field(img_hit, "events"))[0], "evidence"),
        "image match"
    );

    // 4. Search-time video-conditioned DTW retrieval (query clip = real playable movie).
    let vid_only = home.cli(
        "search",
        &format!(
            r#"{{"reference_video":{},"visual_confidence":0.85}}"#,
            quote(&source)
        ),
    );
    assert_eq!(num(&vid_only, "reused"), 1);
    assert!(num(&vid_only, "total") >= 1, "{vid_only:?}");
    assert_eq!(
        value(
            &list(field(&list(field(&vid_only, "results"))[0], "events"))[0],
            "evidence"
        ),
        "video match"
    );

    // 5. Search-time audio-conditioned DTW retrieval (query WAV against stored acoustic frames).
    let track = disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(include_bytes!(
        "fixtures/spoken_language/english_speech.mp3"
    ))
    .unwrap();
    let ref_wav = home.0.join("clip.wav");
    let slice_len = track.sample_rate as usize * track.channels;
    wave(
        &ref_wav,
        track.sample_rate,
        track.channels,
        &track.samples[..slice_len],
    );
    let aud_only = home.cli(
        "search",
        &format!(
            r#"{{"reference_audio":{},"speech_confidence":0.85}}"#,
            quote(&ref_wav)
        ),
    );
    assert_eq!(num(&aud_only, "reused"), 1);
    assert!(num(&aud_only, "total") >= 1, "{aud_only:?}");
    assert_eq!(
        value(
            &list(field(&list(field(&aud_only, "results"))[0], "events"))[0],
            "evidence"
        ),
        "audio match"
    );

    // 6. Joint text + reference_image multimodal fusion and scoped missing-reference failure.
    let joint = home.cli(
        "search",
        &format!(
            r#"{{"query":"visual:red","reference_image":{},"visual_confidence":0.85}}"#,
            quote(&red_ref)
        ),
    );
    assert_eq!(num(&joint, "total"), 1, "{joint:?}");
    home.refused(r#"{"reference_image":"missing_ref.png"}"#);
    assert_eq!(snapshot, fs::read(&index_file).unwrap());

    // 7. Explicit Native-only mode (`ai_assist: "off"`).
    let off = home.cli("search", r#"{"query":"ocr:exit","ai_assist":"off"}"#);
    assert_eq!(value(field(&off, "ai"), "status"), "disabled");

    // 8. Optional pluggable AI peer over local loopback HTTP for open-vocabulary vision indexing.
    let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
    let port = listener.local_addr().unwrap().port();
    let stop_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let stop_srv = stop_flag.clone();
    listener.set_nonblocking(true).unwrap();
    let peer_thread = std::thread::spawn(move || {
        while !stop_srv.load(std::sync::atomic::Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    let mut raw = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let mut header_end = None;
                    let mut content_len = 0usize;
                    loop {
                        let n = stream.read(&mut chunk).unwrap_or(0);
                        if n == 0 {
                            break;
                        }
                        raw.extend_from_slice(&chunk[..n]);
                        if header_end.is_none() {
                            if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                                let end = pos + 4;
                                header_end = Some(end);
                                let head = String::from_utf8_lossy(&raw[..end]);
                                for line in head.lines() {
                                    if let Some((k, v)) = line.split_once(':') {
                                        if k.trim().eq_ignore_ascii_case("content-length") {
                                            content_len = v.trim().parse().unwrap_or(0);
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(end) = header_end {
                            if raw.len() >= end + content_len {
                                break;
                            }
                        }
                    }
                    let req = String::from_utf8_lossy(&raw);
                    let content = if req.contains("data:image/png;base64,") {
                        r#"{"caption":"express locomotive arriving at misty harbour","objects":["locomotive","harbour"]}"#
                    } else if req.contains("Expand a video archive search query") {
                        r#"{"terms":["locomotive","harbour","train"]}"#
                    } else {
                        r#"{"scores":[{"index":0,"score":0.95}]}"#
                    };
                    let body = format!(
                        r#"{{"choices":[{{"message":{{"content":{}}}}}]}}"#,
                        canonical_json(&Json::Str(content.into()))
                    );
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    let _ = stream.flush();
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(_) => break,
            }
        }
    });
    fs::write(
        home.0.join("providers.json"),
        format!(
            r#"{{"enabled":true,"providers":[{{"id":"loopback-vision","kind":"chat","url":"http://127.0.0.1:{port}","model":"demo","capabilities":["vision","text"]}}]}}"#
        ),
    )
    .unwrap();
    let ai_idx = home.cli(
        "reindex",
        &format!(r#"{{"source":{},"ai_assist":"on"}}"#, quote(&source)),
    );
    assert_eq!(value(field(&ai_idx, "ai"), "status"), "active");
    let ai_search = home.cli("search", r#"{"query":"locomotive at misty harbour"}"#);
    assert!(num(&ai_search, "total") >= 1, "{ai_search:?}");
    let ai_ev = &list(field(&list(field(&ai_search, "results"))[0], "events"))[0];
    assert_eq!(value(ai_ev, "evidence"), "ai vision");
    stop_flag.store(true, std::sync::atomic::Ordering::Relaxed);
    peer_thread.join().unwrap();
}
