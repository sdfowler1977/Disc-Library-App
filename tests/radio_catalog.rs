//! Exercise real CLI processes with separate data folders and no public network.
use serde_json::{json, Value};
use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Command, Output},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

struct Library(PathBuf);
impl Library {
    fn new() -> Self {
        let directory = std::env::temp_dir().join(format!(
            "radio-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&directory).unwrap();
        Self(directory)
    }
    fn file(&self, name: &str, bytes: impl AsRef<[u8]>) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
    fn command(&self) -> Command {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_disc-library"));
        cmd.env("DISC_LIBRARY_DATA", &self.0);
        cmd
    }
    fn run(&self, request: Value) -> Output {
        self.command()
            .args(["--radio-catalog", &request.to_string()])
            .output()
            .unwrap()
    }
    fn call(&self, request: Value) -> Value {
        parse(self.run(request))
    }
    fn failure(&self, request: Value) -> String {
        let out = self.run(request);
        assert!(!out.status.success(), "{:?}", out);
        String::from_utf8(out.stderr).unwrap()
    }
}
fn parse(output: Output) -> Value {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}
impl Drop for Library {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn directories_offline_subscriptions_refresh_and_guid_rotation() {
    let app = Library::new();
    let path=app.file("stations.xml",r#"<directory>
      <entry><listen_url/></entry>
      <entry><server_name>Club &amp; Culture</server_name><listen_url>http://127.0.0.1:18011/club</listen_url><bitrate>192</bitrate><genre>Talk</genre><server_type>audio/mpeg</server_type></entry>
    </directory>"#);
    let listing = app.call(json!({"action":"discover","source":path,"query":"TALK culture"}));
    assert_eq!(listing["entries"][0]["title"], "Club & Culture");
    assert_eq!(listing["entries"][0]["bitrate_kbps"], 192);
    let station = &listing["entries"][0]["id"];
    app.call(json!({"action":"favorite","id":station}));
    let path=app.file("feeds.json",r#"{"results":[{"collectionName":"Stories","feedUrl":"http://127.0.0.1:18012/stories.rss","primaryGenreName":"Drama"},{"name":"Talk","url_resolved":"http://127.0.0.1:18013/talk","country":"Netherlands","bitrate":128}]}"#);
    assert_eq!(
        app.call(json!({"action":"import","source":path}))["imported"],
        2
    );
    assert_eq!(
        app.call(json!({"action":"search","query":"netherlands"}))["total"],
        1
    );
    let path=app.file("subscriptions.opml",r#"<?xml version="1.0"?><opml version="2.0"><body><outline text="Science"><outline title="Archive" xmlUrl="dispatch.rss"/><outline text="Audio" xmlUrl="show.atom"/></outline></body></opml>"#);
    app.call(json!({"action":"import","source":path}));
    assert_eq!(
        app.call(json!({"action":"list","kind":"subscription"}))["total"],
        2
    );
    let rss = |suffix: &str| {
        format!(
            r#"<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd"><channel><title>Dispatch</title>
        <item><guid>shared</guid><title><![CDATA[Sun < Earth]]></title><itunes:duration>01:35</itunes:duration>
        <enclosure url="clip.mp3?x=1&amp;t={suffix}" type="audio/mpeg"/></item>
        <item><guid>shared</guid><title><![CDATA[Sun < Earth]]></title><itunes:duration>01:35</itunes:duration>
        <enclosure url="clip.mp3?x=1&amp;t={suffix}" type="audio/mpeg"/></item></channel></rss>"#
        )
    };
    app.file("dispatch.rss", rss("old"));
    app.file("show.atom",r#"<feed xmlns="http://www.w3.org/2005/Atom" xml:base="audio/"><title>Show</title>
        <entry><id>shared</id><title>Caf&#233;</title><published>2025-06-01</published><link rel="alternate" href="page"/><link rel="enclosure" type="audio/mp4" href="talk.m4a"/></entry></feed>"#);
    assert_eq!(
        app.call(json!({"action":"refresh"}))["feeds"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    let first = app.call(json!({"action":"list","kind":"episode"}));
    assert_eq!(first["total"], 2);
    assert_eq!(first["entries"][0]["title"], "Sun < Earth");
    assert_eq!(first["entries"][0]["duration"], "01:35");
    assert_eq!(first["entries"][1]["title"], "Café");
    assert!(first["entries"][1]["url"]
        .as_str()
        .unwrap()
        .ends_with("/audio/talk.m4a"));
    app.file("dispatch.rss", rss("fresh"));
    app.call(json!({"action":"refresh"}));
    let latest = app.call(json!({"action":"list","kind":"episode"}));
    assert_eq!(latest["total"], 2);
    assert_eq!(latest["entries"][0]["id"], first["entries"][0]["id"]);
    assert!(latest["entries"][0]["url"]
        .as_str()
        .unwrap()
        .ends_with("?x=1&t=fresh"));
    let bad = app.file("bad.rss", "<rss><channel></rss>");
    assert!(app
        .failure(json!({"action":"import","source":bad}))
        .contains("XML"));
    assert_eq!(
        app.call(json!({"action":"list","kind":"favorite"}))["entries"][0]["id"],
        *station
    );
    app.call(json!({"action":"favorite","id":station,"enabled":false}));
    assert_eq!(
        app.call(json!({"action":"list","kind":"favorite"}))["total"],
        0
    );
}

#[test]
fn nested_playlists_best_variant_and_offline_hls_recording() {
    let app = Library::new();
    let pls=app.file("program.pls","[playlist]\nTitle2=Backup\nFile2=unavailable.m3u\nfile1=channel.m3u\ntitle1=Primary\nNumberOfEntries=2\nVersion=2\n");
    app.file(
        "channel.m3u",
        "\u{feff}#EXTM3U\n#EXTINF:-1 group-title=\"Talk\",Evening edition\nmaster.m3u8\n",
    );
    app.file("master.m3u8","#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=64000\nlow.m3u8\n#EXT-X-STREAM-INF:BANDWIDTH=256000\nhigh.m3u8\n");
    app.file("high.m3u8","#EXTM3U\n#EXT-X-MEDIA-SEQUENCE:37\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\nfirst.aac\n#EXTINF:2,\nsecond.aac\n#EXT-X-ENDLIST\n");
    let frame = [
        0xff, 0xf1, 0x50, 0x80, 0x01, 0xbf, 0xfc, 0x21, 0x10, 0x04, 0x60, 0x8c, 0x1c,
    ];
    app.file("first.aac", frame);
    app.file("second.aac", frame);
    let result = app.call(json!({"action":"import","source":pls}));
    assert_eq!(result["entries"][0]["title"], "Primary");
    let selected = app.call(json!({"action":"resolve","source":pls}));
    assert_eq!(selected["entry"]["bitrate_kbps"], 256);
    assert!(selected["entry"]["url"]
        .as_str()
        .unwrap()
        .ends_with("/high.m3u8"));
    assert_eq!(selected["details"]["segments"], 2);
    for mode in ["standard", "performance", "yolo"] {
        let output = parse(
            app.command()
                .args([
                    "--memory-budget-mode",
                    mode,
                    "--radio-catalog",
                    "record",
                    &json!({"source":pls,"duration":60,"folder":app.0.join(mode)}).to_string(),
                ])
                .output()
                .unwrap(),
        );
        let path = output["job"]["output"]["path"].as_str().unwrap();
        assert_eq!(fs::read(path).unwrap(), frame.repeat(2));
    }
    let loop_path = app.file("loop.m3u", "#EXTM3U\nloop.m3u\n");
    assert!(app
        .failure(json!({"action":"resolve","source":loop_path}))
        .contains("loop"));
    let path = app.file(
        "links.m3u",
        "#EXTM3U\n#EXTINF:-1,Club\nhttp://127.0.0.1:18011/club\n",
    );
    assert_eq!(
        app.call(json!({"action":"resolve","source":path}))["details"]["opened"],
        false
    );
    let path = app.file(
        "protected.m3u8",
        "#EXTM3U\n#EXT-X-KEY:METHOD=SAMPLE-AES\n#EXTINF:2,\nfirst.aac\n",
    );
    assert!(app
        .failure(json!({"action":"resolve","source":path}))
        .contains("DRM"));
}

fn server(
    count: usize,
    reply: impl Fn(&str) -> Vec<u8> + Send + 'static,
) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    listener.set_nonblocking(true).unwrap();
    let handle = thread::spawn(move || {
        let until = Instant::now() + Duration::from_secs(25);
        for _ in 0..count {
            let mut socket = loop {
                if let Ok((s, _)) = listener.accept() {
                    break s;
                }
                assert!(Instant::now() < until);
                thread::sleep(Duration::from_millis(5));
            };
            socket
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut data = Vec::new();
            while !data.ends_with(b"\r\n\r\n") {
                let mut b = [0; 1024];
                let n = socket.read(&mut b).unwrap();
                assert!(n > 0);
                data.extend_from_slice(&b[..n]);
            }
            let request = String::from_utf8(data).unwrap();
            assert!(request.contains("Icy-MetaData: 1"));
            assert!(!request.to_lowercase().contains("cookie:"));
            socket
                .write_all(&reply(request.split_whitespace().nth(1).unwrap()))
                .unwrap();
        }
    });
    (url, handle)
}
fn response(text: &str) -> Vec<u8> {
    format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{text}",
        text.len()
    )
    .into_bytes()
}

#[test]
fn redirected_playlist_fallback_icy_chunks_and_scoped_failures() {
    let app = Library::new();
    let (url, server) = server(8, |path| {
        match path {
        "/start"=>b"HTTP/1.1 302 Found\r\nLocation: /radio/list.pls\r\n\r\n".to_vec(),
        "/radio/list.pls"=>response("[playlist]\nFile1=dead\nFile2=../live?quality=best\n"),
        "/radio/dead"=>b"HTTP/1.1 404 Not Found\r\n\r\n".to_vec(),
        "/live?quality=best"=>{
            let mut body=b"ICY 200 OK\r\nContent-Type: audio/aac\r\nicy-name: The Desk\r\nicy-metaint: 7\r\nTransfer-Encoding: chunked\r\n\r\n8\r\n\xff\xf1\x50\x80\x01\xbf\xfc\x02\r\n".to_vec();
            body.extend(format!("20\r\n{:\0<32}\r\n","StreamTitle='News';").as_bytes());
            body.extend(b"6\r\n\x21\x10\x04\x60\x8c\x1c\r\n0\r\n\r\n");
            body
        }
        "/short"=>b"HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: 10\r\n\r\nabc".to_vec(),
        "/loop"=>b"HTTP/1.1 307 Redirect\r\nLocation: /loop\r\n\r\n".to_vec(),
        "/unsafe"=>b"HTTP/1.1 302 Redirect\r\nLocation: file:///notes\r\n\r\n".to_vec(),
        "/guide"=>response("<rss><channel><title>Desk</title><item><enclosure url=\"/show.mp3\"/></item></channel></rss>"),
        _=>panic!("Unexpected request {path}"),
    }
    });
    let result = app.call(json!({"action":"record","source":format!("{url}/start"),"duration":60}));
    let output = &result["job"]["output"];
    assert_eq!(output["titles"], json!([[7, "News"]]));
    assert_eq!(output["station"], "The Desk");
    assert_eq!(
        fs::read(output["path"].as_str().unwrap()).unwrap(),
        b"\xff\xf1\x50\x80\x01\xbf\xfc\x21\x10\x04\x60\x8c\x1c"
    );
    assert!(app
        .failure(json!({"action":"record","source":format!("{url}/short")}))
        .contains("Truncated"));
    assert!(app
        .failure(json!({"action":"resolve","source":format!("{url}/loop")}))
        .contains("loop"));
    assert!(app
        .failure(json!({"action":"resolve","source":format!("{url}/unsafe")}))
        .contains("unsafe"));
    let report = app.call(json!({"action":"import","source":format!("{url}/guide")}));
    assert_eq!(report["entries"][1]["url"], format!("{url}/show.mp3"));
    assert_eq!(
        app.call(json!({"action":"jobs"}))["jobs"][0]["state"],
        "failed"
    );
    server.join().unwrap();
}

#[test]
fn feed_schedule_refreshes_first_episode_and_skips_an_existing_download() {
    let app = Library::new();
    let setting = parse(
        app.command()
            .args(["--settings-set", "radio.duration_seconds=45"])
            .output()
            .unwrap(),
    );
    assert_eq!(setting["value"], 45);
    let feed = |name: &str| {
        app.file("daily.rss",format!(r#"<rss><channel><title>Daily</title><item><title>{name}</title><guid>{name}</guid><enclosure url="{name}.aac" type="audio/aac"/></item></channel></rss>"#))
    };
    let frame = b"\xff\xf1\x50\x80\x01\xbf\xfc\x21\x10\x04\x60\x8c\x1c";
    app.file("morning.aac", frame);
    app.file("evening.aac", frame.repeat(2));
    let listing = app.call(json!({"action":"import","source":feed("morning")}));
    let id = &listing["entries"][0]["id"];
    assert_eq!(
        app.call(json!({"action":"list","kind":"recent"}))["total"],
        2
    );
    let capture = || app.call(json!({"action":"record","id":id}))["job"].clone();
    let first = capture();
    assert_eq!(first["duration"], 45);
    assert_eq!(first["output"]["bytes"], 13);
    assert_eq!(capture()["state"], "unchanged");
    feed("evening");
    let second = capture();
    assert_eq!(second["episode"]["title"], "evening");
    assert_eq!(second["output"]["bytes"], 26);
    assert_eq!(
        app.call(json!({"action":"list","kind":"episode","id":id}))["total"],
        2
    );
}

#[test]
fn hls_audio_rendition_and_explicit_and_implicit_ranges() {
    let app = Library::new();
    let master = app.file(
        "master.m3u8",
        concat!("#EXTM3U\n",
        "#EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"voice\",NAME=\"News\",DEFAULT=YES,URI=\"audio.m3u8\"\n",
        "#EXT-X-STREAM-INF:BANDWIDTH=3000000,RESOLUTION=1920x1080,AUDIO=\"voice\"\nvideo.m3u8\n"),
    );
    app.file(
        "audio.m3u8",
        concat!(
            "#EXTM3U\n#EXT-X-TARGETDURATION:1\n",
            "#EXTINF:1,\n#EXT-X-BYTERANGE:13@4\nclip.aac\n",
            "#EXTINF:1,\n#EXT-X-BYTERANGE:13\nclip.aac\n#EXT-X-ENDLIST\n"
        ),
    );
    let frame = b"\xff\xf1\x50\x80\x01\xbf\xfc\x21\x10\x04\x60\x8c\x1c";
    let mut bytes = vec![0; 4];
    bytes.extend(frame.repeat(2));
    app.file("clip.aac", bytes);
    let result = app.call(json!({"action":"record","source":master}));
    assert_eq!(result["job"]["output"]["segments"], 2);
    assert_eq!(
        fs::read(result["job"]["output"]["path"].as_str().unwrap()).unwrap(),
        frame.repeat(2)
    );
    let bad=app.file("missing.m3u8","#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2,\n#EXT-X-BYTERANGE:99@0\nclip.aac\n#EXT-X-ENDLIST\n");
    assert!(app
        .failure(json!({"action":"record","source":bad}))
        .contains("Incomplete HLS byte range"));
}

#[test]
fn active_cancellation_prevents_publication_and_retry_is_explicit() {
    let app = Library::new();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let source = format!("http://{}/stream", listener.local_addr().unwrap());
    let (tx, rx) = std::sync::mpsc::channel();
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        let mut buf = [0; 2048];
        assert!(socket.read(&mut buf).unwrap() > 0);
        socket
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Type: audio/aac\r\n\r\n")
            .unwrap();
        tx.send(()).unwrap();
        for _ in 0..200 {
            if socket
                .write_all(b"\xff\xf1\x50\x80\x01\xbf\xfc\x21\x10\x04\x60\x8c\x1c")
                .is_err()
            {
                break;
            }
            thread::sleep(Duration::from_millis(10));
        }
    });
    let job = app.call(json!({"action":"schedule","source":source,"duration":30}));
    let id = &job["job"]["id"];
    let runner = app
        .command()
        .args(["--radio-catalog", "run_due"])
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    rx.recv_timeout(Duration::from_secs(10)).unwrap();
    assert_eq!(
        app.call(json!({"action":"jobs"}))["jobs"][0]["state"],
        "recording"
    );
    app.call(json!({"action":"cancel","id":id}));
    let result = parse(runner.wait_with_output().unwrap());
    assert_eq!(result["jobs"][0]["state"], "cancelled");
    assert!(result["jobs"][0]["output"].is_null());
    server.join().unwrap();
    let start = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs()
        + 3600;
    assert_eq!(
        app.call(json!({"action":"retry","id":id,"start":start}))["job"]["state"],
        "scheduled"
    );
    assert!(app.call(json!({"action":"run_due"}))["jobs"]
        .as_array()
        .unwrap()
        .is_empty());
}

#[test]
fn interrupted_publication_and_missed_window_recover_without_network() {
    let app = Library::new();
    let path = app.file(
        "audio.aac",
        b"\xff\xf1\x50\x80\x01\xbf\xfc\x21\x10\x04\x60\x8c\x1c",
    );
    let first = app.call(json!({"action":"record","source":path}));
    let job = &first["job"];
    let final_path = PathBuf::from(job["output"]["path"].as_str().unwrap());
    let staging = final_path.parent().unwrap().join(format!(
        "Recording__{}.part",
        job["attempt"].as_str().unwrap()
    ));
    fs::hard_link(&final_path, &staging).unwrap();
    app.call(json!({"action":"schedule","source":path,"repeat_seconds":3600,"duration":30}));
    let jobs_resp = app.call(json!({"action":"jobs"}));
    let catalog = PathBuf::from(jobs_resp["catalog_path"].as_str().unwrap());
    let mut data: Value = serde_json::from_slice(&fs::read(&catalog).unwrap()).unwrap();
    let jobs = &mut data["jobs"];
    jobs[0]["state"] = json!("publishing");
    jobs[0]["staged"] = jobs[0]["output"].take();
    jobs[0]["entry"]["url"] = json!("file:///missing");
    jobs[1]["start"] = json!(1);
    fs::write(&catalog, data.to_string()).unwrap();
    let result = app.call(json!({"action":"run_due"}));
    assert_eq!(result["failed"], 1);
    assert_eq!(result["jobs"][0]["state"], "missed");
    assert_eq!(result["jobs"][1]["state"], "completed");
    assert!(final_path.is_file() && !staging.exists());
    assert_eq!(
        app.call(json!({"action":"jobs"}))["jobs"][0]["state"],
        "scheduled"
    );
}

#[test]
fn scheduler_survives_process_exit_and_parallel_claims() {
    let app = Library::new();
    let audio=app.file("clip.wav",b"RIFF&\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x02\0\0\0\0\0");
    let job =
        app.call(json!({"action":"schedule","source":audio,"repeat_seconds":3600,"duration":120}));
    let id = job["job"]["id"].as_u64().unwrap();
    let tasks: Vec<_> = (0..2)
        .map(|_| {
            app.command()
                .args(["--radio-catalog", "run_due"])
                .stdout(std::process::Stdio::piped())
                .spawn()
                .unwrap()
        })
        .collect();
    let runs: usize = tasks
        .into_iter()
        .map(|t| {
            parse(t.wait_with_output().unwrap())["jobs"]
                .as_array()
                .unwrap()
                .len()
        })
        .sum();
    assert_eq!(runs, 1);
    let jobs = app.call(json!({"action":"jobs"}));
    assert_eq!(jobs["total"], 2);
    let result = &jobs["jobs"][1];
    assert_eq!(result["id"], id);
    assert_eq!(result["state"], "completed");
    assert_eq!(
        fs::read(Path::new(result["output"]["path"].as_str().unwrap())).unwrap(),
        fs::read(audio).unwrap()
    );
    let next = &jobs["jobs"][0];
    assert_eq!(
        next["start"].as_u64().unwrap(),
        result["start"].as_u64().unwrap() + 3600
    );
    assert_eq!(
        app.call(json!({"action":"cancel","id":next["id"]}))["job"]["state"],
        "cancelled"
    );
    assert_eq!(app.call(json!({"action":"run_due"}))["jobs"], json!([]));
}

#[test]
fn runtime_configurable_directory_endpoints_and_sequence_free_unique_filenames() {
    let app = Library::new();
    // Unconfigured directory shortcuts must fail cleanly without reaching any external host.
    assert!(app
        .failure(json!({"action":"discover","source":"stations"}))
        .contains("radio.station_directory_url"));
    assert!(app
        .failure(json!({"action":"discover","source":"podcasts"}))
        .contains("radio.podcast_directory_url"));

    // Configure both directory endpoints via Settings and verify offline local discovery works.
    let stations_xml = app.file(
        "local-stations.xml",
        r#"<directory><entry><server_name>Studio Jazz</server_name><listen_url>http://127.0.0.1:18050/jazz.mp3</listen_url><genre>Jazz</genre><bitrate>256</bitrate><server_type>audio/mpeg</server_type></entry></directory>"#,
    );
    let podcasts_opml = app.file(
        "local-podcasts.opml",
        r#"<opml version="2.0"><body><outline text="Tech"><outline title="Sound Desk" xmlUrl="http://127.0.0.1:18051/feed.rss"/></outline></body></opml>"#,
    );
    parse(
        app.command()
            .args([
                "--settings-set",
                &format!("radio.station_directory_url={}", stations_xml.display()),
            ])
            .output()
            .unwrap(),
    );
    parse(
        app.command()
            .args([
                "--settings-set",
                &format!("radio.podcast_directory_url={}", podcasts_opml.display()),
            ])
            .output()
            .unwrap(),
    );
    let discovered_stations = app.call(json!({"action":"discover","source":"stations"}));
    assert_eq!(discovered_stations["entries"][0]["title"], "Studio Jazz");
    let discovered_podcasts = app.call(json!({"action":"discover","source":"podcasts"}));
    assert_eq!(discovered_podcasts["entries"][0]["title"], "Sound Desk");

    // Master add/search/favorite and unified catalog operations share the same store.
    let added = app.call(json!({
        "action": "add",
        "name": "Local Classical",
        "genre": "Classical",
        "url": "http://127.0.0.1:18052/classical.mp3"
    }));
    assert_eq!(added["catalog_total"], 3);
    let master_search = parse(
        app.command()
            .args(["--radio-catalog", "search", "--query", "Classical"])
            .output()
            .unwrap(),
    );
    assert_eq!(master_search["total_matches"], 1);
    assert_eq!(master_search["results"][0]["name"], "Local Classical");

    // Two recordings with the same title and same start timestamp must produce distinct,
    // sequence-free filenames containing no job sequence number.
    let wav = b"RIFF&\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data\x02\0\0\0\0\0";
    let clip_a = app.file("clip-a.wav", wav);
    let clip_b = app.file("clip-b.wav", wav);
    let out_dir = app.0.join("recs");
    let start = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_secs();
    let rec_a = app.call(json!({
        "action": "record",
        "source": clip_a,
        "title": "Evening Bulletin",
        "start": start,
        "duration": 30,
        "folder": out_dir
    }));
    let rec_b = app.call(json!({
        "action": "record",
        "source": clip_b,
        "title": "Evening Bulletin",
        "start": start,
        "duration": 30,
        "folder": out_dir
    }));
    let path_a = PathBuf::from(rec_a["job"]["output"]["path"].as_str().unwrap());
    let path_b = PathBuf::from(rec_b["job"]["output"]["path"].as_str().unwrap());
    assert_ne!(path_a, path_b, "same-second recordings must remain unique");
    assert_eq!(fs::read(&path_a).unwrap(), wav);
    assert_eq!(fs::read(&path_b).unwrap(), wav);
    for (rec, path) in [(&rec_a, &path_a), (&rec_b, &path_b)] {
        let name = path.file_name().unwrap().to_str().unwrap();
        let job_id = rec["job"]["id"].as_u64().unwrap();
        assert!(
            !name.contains(&format!(" - {job_id}")),
            "filename must not embed job sequence number: {name}"
        );
        assert!(
            !name.contains(&format!("-{job_id}.")),
            "filename must not end with job sequence number: {name}"
        );
        assert!(name.starts_with("Evening Bulletin__"), "{name}");
        assert!(name.ends_with(".wav"), "{name}");
    }
}

#[test]
fn inline_text_import_handles_all_supported_catalog_formats() {
    let app = Library::new();

    // 1. Inline OPML: `discover` does not subscribe, `import` subscribes.
    let opml = r#"<?xml version="1.0"?>
<opml version="2.0">
  <body>
    <outline text="Science">
      <outline title="Orbit Cast" xmlUrl="http://127.0.0.1:18101/orbit.rss"/>
    </outline>
  </body>
</opml>"#;
    let opml_disc = app.call(json!({"action": "discover", "text": opml}));
    assert_eq!(opml_disc["format"], "opml");
    assert_eq!(opml_disc["imported"], 1);
    assert_eq!(opml_disc["entries"][0]["kind"], "feed");
    assert_eq!(opml_disc["entries"][0]["subscribed"], false);

    let opml_imp = app.call(json!({"action": "import", "text": opml}));
    assert_eq!(opml_imp["format"], "opml");
    assert_eq!(opml_imp["imported"], 1);
    assert_eq!(opml_imp["entries"][0]["kind"], "feed");
    assert_eq!(opml_imp["entries"][0]["subscribed"], true);

    // 2. Inline RSS (no external file/URL): feed + episode persist and stay linked.
    let rss = r#"<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Inline Science Radio</title>
    <language>en</language>
    <item>
      <guid>inline-rss-ep-1</guid>
      <title>Quantum Optics</title>
      <pubDate>Tue, 10 Mar 2026 12:00:00 GMT</pubDate>
      <itunes:duration>18:45</itunes:duration>
      <enclosure url="http://127.0.0.1:18102/quantum-optics.mp3" type="audio/mpeg"/>
    </item>
  </channel>
</rss>"#;
    let rss_imp = app.call(json!({"action": "import", "text": rss}));
    assert_eq!(rss_imp["format"], "rss");
    assert_eq!(rss_imp["imported"], 2);
    assert_eq!(rss_imp["added"], 2);
    assert_eq!(rss_imp["entries"][0]["kind"], "feed");
    assert_eq!(rss_imp["entries"][0]["title"], "Inline Science Radio");
    assert_eq!(rss_imp["entries"][1]["kind"], "episode");
    assert_eq!(rss_imp["entries"][1]["title"], "Quantum Optics");
    assert_eq!(rss_imp["entries"][1]["published"], "Tue, 10 Mar 2026 12:00:00 GMT");

    // 3. Inline Atom with self link and enclosure.
    let atom = r#"<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Field Notes Atom</title>
  <link rel="self" href="http://127.0.0.1:18103/field-notes.atom"/>
  <entry>
    <id>atom-ep-7</id>
    <title>Alpine Acoustic Survey</title>
    <published>2026-07-19</published>
    <link rel="enclosure" type="audio/mp4" href="http://127.0.0.1:18103/alpine-survey.m4a"/>
  </entry>
</feed>"#;
    let atom_imp = app.call(json!({"action": "import", "text": atom}));
    assert_eq!(atom_imp["format"], "atom");
    assert_eq!(atom_imp["imported"], 2);
    assert_eq!(atom_imp["entries"][0]["url"], "http://127.0.0.1:18103/field-notes.atom");
    assert_eq!(atom_imp["entries"][1]["url"], "http://127.0.0.1:18103/alpine-survey.m4a");
    assert_eq!(atom_imp["entries"][1]["published"], "2026-07-19");

    // 4. Inline HLS master and media playlists.
    let hls_master = concat!(
        "#EXTM3U\n",
        "#EXT-X-STREAM-INF:BANDWIDTH=128000,CODECS=\"mp4a.40.2\"\n",
        "http://127.0.0.1:18104/low.m3u8\n",
        "#EXT-X-STREAM-INF:BANDWIDTH=320000,CODECS=\"mp4a.40.2\"\n",
        "http://127.0.0.1:18104/high.m3u8\n"
    );
    let hls_m_imp = app.call(json!({"action": "import", "text": hls_master}));
    assert_eq!(hls_m_imp["format"], "hls_master");
    assert_eq!(hls_m_imp["imported"], 2);
    assert!(hls_m_imp["entries"]
        .as_array()
        .unwrap()
        .iter()
        .any(|e| e["url"] == "http://127.0.0.1:18104/high.m3u8" && e["bitrate_kbps"] == 320));

    let hls_media = concat!(
        "#EXTM3U\n",
        "#EXT-X-TARGETDURATION:4\n",
        "#EXTINF:4,\n",
        "http://127.0.0.1:18105/seg-one.aac\n",
        "#EXTINF:4,\n",
        "http://127.0.0.1:18105/seg-two.aac\n",
        "#EXT-X-ENDLIST\n"
    );
    let hls_media_imp = app.call(json!({"action": "import", "text": hls_media}));
    assert_eq!(hls_media_imp["format"], "hls_media");
    assert_eq!(hls_media_imp["imported"], 1);
    assert_eq!(hls_media_imp["entries"][0]["codec"], "HLS");

    // 5. Inline M3U, PLS, XSPF, XML station directory, and JSON (including country/language).
    let m3u = "#EXTM3U\n#EXTINF:-1 group-title=\"Jazz\" tvg-country=\"Japan\" tvg-language=\"Japanese\",Tokyo Quartet FM\nhttp://127.0.0.1:18106/tokyo-jazz.mp3\n";
    let m3u_imp = app.call(json!({"action": "import", "text": m3u}));
    assert_eq!(m3u_imp["format"], "m3u");
    assert_eq!(m3u_imp["imported"], 1);

    let pls = "[playlist]\nNumberOfEntries=1\nFile1=http://127.0.0.1:18107/folk-pls.aac\nTitle1=Harbor Folk PLS\n";
    let pls_imp = app.call(json!({"action": "import", "text": pls}));
    assert_eq!(pls_imp["format"], "pls");
    assert_eq!(pls_imp["imported"], 1);

    let xspf = "<playlist><trackList><track><location>http://127.0.0.1:18108/chamber.ogg</location><title>Chamber XSPF</title><annotation>Classical</annotation></track></trackList></playlist>";
    let xspf_imp = app.call(json!({"action": "import", "text": xspf}));
    assert_eq!(xspf_imp["format"], "xspf");
    assert_eq!(xspf_imp["imported"], 1);

    let station_xml = "<directory><entry><server_name>Nordic Ambient</server_name><listen_url>http://127.0.0.1:18109/ambient.mp3</listen_url><genre>Ambient</genre><bitrate>256</bitrate><server_type>audio/mpeg</server_type></entry></directory>";
    let dir_imp = app.call(json!({"action": "import", "text": station_xml}));
    assert_eq!(dir_imp["format"], "directory");
    assert_eq!(dir_imp["imported"], 1);

    let json_dir = r#"[{"name":"Berlin Synth JSON","url":"http://127.0.0.1:18110/synth.flac","genre":"Electronic","country":"Germany","language":"German","codec":"flac","bitrate":512,"tags":["modular","live"]}]"#;
    let json_imp = app.call(json!({"action": "import", "text": json_dir}));
    assert_eq!(json_imp["format"], "json");
    assert_eq!(json_imp["imported"], 1);

    // Scoped failure: malformed inline XML must fail without disturbing persisted catalog entries.
    assert!(app
        .failure(json!({"action": "import", "text": "<opml><body></opml>"}))
        .contains("XML"));
    assert_eq!(app.call(json!({"action": "list"}))["total"], 13);
}

#[test]
fn search_aligns_entries_and_results_scope_and_matches_urls_and_dates() {
    let app = Library::new();

    let feed_a_rss = r#"<rss version="2.0">
  <channel>
    <title>Alpha Journal</title>
    <link rel="self" href="http://127.0.0.1:18120/alpha.rss"/>
    <item>
      <guid>alpha-1</guid>
      <title>Signal Briefing</title>
      <pubDate>2026-04-12</pubDate>
      <enclosure url="http://127.0.0.1:18120/media/alpha-briefing.mp3" type="audio/mpeg"/>
    </item>
  </channel>
</rss>"#;
    let feed_b_atom = r#"<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Beta Dispatch</title>
  <link rel="self" href="http://127.0.0.1:18121/beta.atom"/>
  <entry>
    <id>beta-1</id>
    <title>Signal Briefing</title>
    <published>2025-11-03</published>
    <link rel="enclosure" type="audio/mp4" href="http://127.0.0.1:18121/archive/beta-briefing.m4a"/>
  </entry>
</feed>"#;
    let station_json = r#"[{"name":"Signal Briefing FM","url":"http://127.0.0.1:18122/live/signal-fm.aac","genre":"News","country":"Canada","language":"English","codec":"aac","bitrate":192}]"#;

    let alpha = app.call(json!({"action": "import", "text": feed_a_rss}));
    let alpha_feed_id = alpha["entries"][0]["id"].as_u64().unwrap();
    let beta = app.call(json!({"action": "import", "text": feed_b_atom}));
    let beta_feed_id = beta["entries"][0]["id"].as_u64().unwrap();
    let st = app.call(json!({"action": "import", "text": station_json}));
    let station_id = st["entries"][0]["id"].as_u64().unwrap();

    app.call(json!({"action": "subscribe", "id": alpha_feed_id, "enabled": true}));
    app.call(json!({"action": "favorite", "id": station_id, "enabled": true}));

    let assert_aligned = |resp: &Value, expected_count: usize| {
        assert_eq!(resp["total"], expected_count, "{resp}");
        assert_eq!(resp["total_matches"], expected_count, "{resp}");
        let entries = resp["entries"].as_array().unwrap();
        let results = resp["results"].as_array().unwrap();
        assert_eq!(entries.len(), expected_count, "{resp}");
        assert_eq!(results.len(), expected_count, "{resp}");
        let entry_ids: Vec<u64> = entries.iter().map(|e| e["id"].as_u64().unwrap()).collect();
        let result_ids: Vec<u64> = results
            .iter()
            .map(|r| r["catalog_id"].as_u64().unwrap())
            .collect();
        assert_eq!(entry_ids, result_ids, "entries and results diverged: {resp}");
    };

    // Kind scopes must match identically in both `entries` and `results`.
    let stations = app.call(json!({"action": "search", "kind": "station", "query": "Signal"}));
    assert_aligned(&stations, 1);
    assert_eq!(stations["results"][0]["kind"], "station");

    let feeds = app.call(json!({"action": "search", "kind": "feed"}));
    assert_aligned(&feeds, 2);

    let subs = app.call(json!({"action": "search", "kind": "subscription"}));
    assert_aligned(&subs, 1);
    assert_eq!(subs["results"][0]["catalog_id"], alpha_feed_id);

    let favs = app.call(json!({"action": "search", "kind": "favorite"}));
    assert_aligned(&favs, 1);
    assert_eq!(favs["results"][0]["catalog_id"], station_id);

    // Feed `id` scope must constrain BOTH `entries` and `results` to that feed's episodes.
    let alpha_eps = app.call(json!({
        "action": "search",
        "kind": "episode",
        "id": alpha_feed_id,
        "query": "Signal Briefing"
    }));
    assert_aligned(&alpha_eps, 1);
    assert_eq!(
        alpha_eps["results"][0]["url"],
        "http://127.0.0.1:18120/media/alpha-briefing.mp3"
    );

    let beta_eps = app.call(json!({
        "action": "search",
        "kind": "episode",
        "id": beta_feed_id,
        "query": "Signal Briefing"
    }));
    assert_aligned(&beta_eps, 1);
    assert_eq!(
        beta_eps["results"][0]["url"],
        "http://127.0.0.1:18121/archive/beta-briefing.m4a"
    );

    // URL matching must work in both `entries` and `results`.
    let by_url = app.call(json!({"action": "search", "query": "archive/beta-briefing.m4a"}));
    assert_aligned(&by_url, 1);
    assert_eq!(by_url["results"][0]["feed"], "http://127.0.0.1:18121/beta.atom");

    let by_station_url = app.call(json!({"action": "search", "query": "127.0.0.1:18122/live/signal-fm"}));
    assert_aligned(&by_station_url, 1);
    assert_eq!(by_station_url["results"][0]["name"], "Signal Briefing FM");

    // Publication date matching must work in both `entries` and `results`.
    let by_date_alpha = app.call(json!({"action": "search", "query": "2026-04-12"}));
    assert_aligned(&by_date_alpha, 1);
    assert_eq!(by_date_alpha["results"][0]["published"], "2026-04-12");

    let by_date_beta = app.call(json!({"action": "search", "kind": "episode", "query": "2025-11-03"}));
    assert_aligned(&by_date_beta, 1);
    assert_eq!(by_date_beta["results"][0]["published"], "2025-11-03");

    // Structured country filter must also align `entries` and `results`.
    let by_country = app.call(json!({"action": "search", "country": "Canada", "min_bitrate_kbps": 192}));
    assert_aligned(&by_country, 1);
    assert_eq!(by_country["results"][0]["catalog_id"], station_id);

    // Scoped failure: unknown kind or unknown feed id fails cleanly without breaking valid search.
    assert!(app
        .failure(json!({"action": "search", "kind": "nonexistent"}))
        .contains("Unknown directory filter"));
    assert!(app
        .failure(json!({"action": "search", "kind": "episode", "id": 999999}))
        .contains("No catalog entry"));
    let still_ok = app.call(json!({"action": "search", "kind": "station", "query": "Signal"}));
    assert_aligned(&still_ok, 1);
}

#[test]
fn configured_transport_timeout_honored_via_settings_and_cli() {
    let app = Library::new();

    // Default setting is 15000 ms, positive values succeed, zero is refused.
    let initial = parse(
        app.command()
            .args(["--settings-get", "radio.transport_timeout_ms"])
            .output()
            .unwrap(),
    );
    assert_eq!(initial["value"], 15000);
    let bad_setting = app
        .command()
        .args(["--settings-set", "radio.transport_timeout_ms=0"])
        .output()
        .unwrap();
    assert!(!bad_setting.status.success());

    // Local HTTP server that stalls 1500 ms before returning an itunes-namespaced RSS feed.
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/slow.rss", listener.local_addr().unwrap());
    let feed_body = concat!(
        r#"<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">"#,
        r#"<channel><title>Timeout Desk</title>"#,
        r#"<item><guid>td-1</guid><title>Late Edition</title>"#,
        r#"<itunes:duration>09:15</itunes:duration>"#,
        r#"<enclosure url="http://127.0.0.1:18140/late.mp3" type="audio/mpeg"/></item>"#,
        r#"</channel></rss>"#
    );
    let server = thread::spawn(move || {
        let mut workers = Vec::new();
        for _ in 0..4 {
            let Ok((mut socket, _)) = listener.accept() else {
                break;
            };
            workers.push(thread::spawn(move || {
                let _ = socket.set_read_timeout(Some(Duration::from_secs(2)));
                let mut req = [0u8; 1024];
                let _ = socket.read(&mut req);
                thread::sleep(Duration::from_millis(1500));
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\n\r\n{}",
                    feed_body.len(),
                    feed_body
                );
                let _ = socket.write_all(resp.as_bytes());
            }));
        }
        for w in workers {
            let _ = w.join();
        }
    });

    // 1. Settings surface: lower timeout to 200 ms -> import must time out well before 15 s.
    let set_low = parse(
        app.command()
            .args(["--settings-set", "radio.transport_timeout_ms=200"])
            .output()
            .unwrap(),
    );
    assert_eq!(set_low["value"], 200);

    let start = Instant::now();
    let failed_via_setting = app.failure(json!({"action": "import", "source": url}));
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "expected configured 200 ms setting to time out promptly, took {:?}: {failed_via_setting}",
        start.elapsed()
    );
    // Scoped failure isolation: catalog remains operational.
    assert_eq!(app.call(json!({"action": "list"}))["total"], 0);

    // 2. CLI --timeout-ms flag overrides the short setting -> succeeds and parses itunes:duration.
    let cli_ok = parse(
        app.command()
            .args([
                "--radio-catalog",
                "import",
                "--source",
                &url,
                "--timeout-ms",
                "5000",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(cli_ok["format"], "rss");
    assert_eq!(cli_ok["entries"][1]["title"], "Late Edition");
    assert_eq!(cli_ok["entries"][1]["duration"], "09:15");

    // 3. CLI JSON timeout_ms overrides a long setting -> times out promptly.
    parse(
        app.command()
            .args(["--settings-set", "radio.transport_timeout_ms=5000"])
            .output()
            .unwrap(),
    );
    let start = Instant::now();
    let failed_via_json = app.failure(json!({
        "action": "resolve",
        "source": url,
        "timeout_ms": 200
    }));
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "expected JSON timeout_ms=200 to time out promptly, took {:?}: {failed_via_json}",
        start.elapsed()
    );

    // 4. Scheduled job carries its configured timeout_ms into run_due.
    let scheduled = app.call(json!({
        "action": "schedule",
        "source": url,
        "duration": 30,
        "timeout_ms": 200
    }));
    assert_eq!(scheduled["job"]["timeout_ms"], 200);
    let start = Instant::now();
    let ran = app.call(json!({"action": "run_due"}));
    assert!(
        start.elapsed() < Duration::from_secs(5),
        "expected scheduled job timeout_ms=200 to time out promptly, took {:?}",
        start.elapsed()
    );
    assert_eq!(ran["failed"], 1);
    assert_eq!(ran["jobs"][0]["state"], "failed");

    // Zero timeout_ms on CLI is rejected cleanly.
    assert!(app
        .failure(json!({"action": "list", "timeout_ms": 0}))
        .contains("greater than zero"));

    server.join().unwrap();
}
