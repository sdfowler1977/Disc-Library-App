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
      <entry><server_name>Club &amp; Culture</server_name><listen_url>http://ibizasonica.streaming-pro.com:8011/sonicaclub</listen_url><bitrate>192</bitrate><genre>Talk</genre><server_type>audio/mpeg</server_type></entry>
    </directory>"#);
    let listing = app.call(json!({"action":"discover","source":path,"query":"TALK culture"}));
    assert_eq!(listing["entries"][0]["title"], "Club & Culture");
    assert_eq!(listing["entries"][0]["bitrate_kbps"], 192);
    let station = &listing["entries"][0]["id"];
    app.call(json!({"action":"favorite","id":station}));
    let path=app.file("feeds.json",r#"{"results":[{"collectionName":"Stories","feedUrl":"http://podcasts.files.bbci.co.uk/p02nrsl2.rss","primaryGenreName":"Drama"},{"name":"Talk","url_resolved":"http://bitsmitter.com:9000/omr","country":"Netherlands","bitrate":128}]}"#);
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
        "#EXTM3U\n#EXTINF:-1,Club\nhttp://ibizasonica.streaming-pro.com:8011/sonicaclub\n",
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
        "Recording-{}-{}.part",
        job["id"],
        job["attempt"].as_str().unwrap()
    ));
    fs::hard_link(&final_path, &staging).unwrap();
    app.call(json!({"action":"schedule","source":path,"repeat_seconds":3600,"duration":30}));
    let catalog = app.0.join("radio/catalog.json");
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
